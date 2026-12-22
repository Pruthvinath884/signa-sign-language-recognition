"""
Central configuration for Signa – Indian Sign Language (ISL) Recognition.
"""

from pathlib import Path
from typing import Dict, List, Optional

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
BACKEND_DIR = BASE_DIR / "backend"
MODEL_DIR = BASE_DIR / "model"
SAVED_MODEL_DIR = MODEL_DIR / "saved_model"
MODEL_VERSIONS_DIR = SAVED_MODEL_DIR / "versions"
MODEL_BACKUPS_DIR = SAVED_MODEL_DIR / "backups"
BENCHMARKS_DIR = SAVED_MODEL_DIR / "benchmarks"
DATASET_DIR = BASE_DIR / "dataset"
COLLECTED_DATA_DIR = DATASET_DIR / "collected"
PROCESSED_DATA_DIR = DATASET_DIR / "processed"
DATASET_BACKUPS_DIR = DATASET_DIR / "backups"
DATASET_SNAPSHOTS_DIR = DATASET_DIR / "snapshots"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
UTILS_DIR = BASE_DIR / "utils"
CONFIG_DIR = BASE_DIR / "config"
SITE_UPLOADS_DIR = CONFIG_DIR / "uploads"
SITE_PUBLISHED_FILE = CONFIG_DIR / "site_published.json"
SITE_DRAFT_FILE = CONFIG_DIR / "site_draft.json"

# Active model and artifact paths
MODEL_FILE = SAVED_MODEL_DIR / "gru_sign_model.keras"
BEST_CHECKPOINT_FILE = SAVED_MODEL_DIR / "gru_best_checkpoint.keras"
LABEL_MAP_FILE = SAVED_MODEL_DIR / "label_map.json"
TRAINING_HISTORY_FILE = SAVED_MODEL_DIR / "training_history.json"
TRAINING_METRICS_FILE = SAVED_MODEL_DIR / "evaluation_metrics.json"
CONFUSION_MATRIX_FILE = SAVED_MODEL_DIR / "confusion_matrix.png"
TRAINING_CURVES_FILE = SAVED_MODEL_DIR / "training_curves.png"
CLASS_DISTRIBUTION_FILE = SAVED_MODEL_DIR / "class_distribution.png"
MODEL_COMPARISON_FILE = SAVED_MODEL_DIR / "model_comparison.json"
PER_CLASS_REPORT_FILE = SAVED_MODEL_DIR / "per_class_report.json"
HAND_LANDMARKER_TASK_FILE = MODEL_DIR / "hand_landmarker.task"
POSE_LANDMARKER_TASK_FILE = MODEL_DIR / "pose_landmarker_lite.task"
FACE_LANDMARKER_TASK_FILE = MODEL_DIR / "face_landmarker.task"

# Processed dataset split paths
DATASET_STATS_FILE = PROCESSED_DATA_DIR / "dataset_summary.json"
LABEL_ENCODER_FILE = PROCESSED_DATA_DIR / "label_encoder.json"

# Feature & sequence dimensions
NUM_HAND_LANDMARKS = 21
COORDS_PER_LANDMARK = 3  # (x, y, z)
NUM_FEATURES = NUM_HAND_LANDMARKS * COORDS_PER_LANDMARK  # 63 features per single hand
TWO_HAND_FEATURES = 2 * NUM_FEATURES  # 126 features for two hands (Left + Right)
INTER_HAND_REL_FEATURES = 10  # Inter-hand displacement, distances & hand-presence flags
TWO_HAND_REL_FEATURES = TWO_HAND_FEATURES + INTER_HAND_REL_FEATURES  # 136
UPPER_BODY_POSE_JOINTS = 8  # L/R shoulder, elbow, wrist, ear/nose normalized to mid-shoulder
POSE_FEATURES = UPPER_BODY_POSE_JOINTS * COORDS_PER_LANDMARK  # 24
FACE_EXPRESSION_FEATURES = 16  # Non-manual head orientation, mouth aperture & brow ratios
MULTIMODAL_FEATURES = (
    TWO_HAND_REL_FEATURES + POSE_FEATURES + FACE_EXPRESSION_FEATURES
)  # 176 total multimodal features
SEQUENCE_LENGTH = 30  # Temporal window length

FEATURE_MODES: Dict[str, int] = {
    "single_hand": NUM_FEATURES,
    "two_hands": TWO_HAND_FEATURES,
    "two_hands_rel": TWO_HAND_REL_FEATURES,
    "multimodal": MULTIMODAL_FEATURES,
}
DEFAULT_FEATURE_MODE = "single_hand"

# Preserved core gestures (existing trained model classes)
CORE_GESTURES: List[str] = ["HELLO", "YES", "NO", "THANK_YOU"]

# 12 Structured Categories for Scalable Indian Sign Language (ISL) Expansion
ISL_CATEGORIES: List[str] = [
    "Greetings",
    "Common Responses",
    "Everyday Communication",
    "Family and Relationships",
    "Food and Drinks",
    "Education",
    "Numbers",
    "Time and Dates",
    "Directions",
    "Emotions",
    "Common Questions",
    "Common Actions",
]

# Verified Indian Sign Language (ISL) vocabulary catalog across 12 categories.
# Every entry carries static/dynamic, handedness, reference provenance, and non-manual guidance.
ISL_GESTURE_CATALOG: List[Dict[str, object]] = [
    # 1. Greetings
    {
        "label": "HELLO",
        "category": "Greetings",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": False,
        "reference_source": "Signa Baseline + ISLRTC Standard Lexicon",
        "how_to_sign": "Open palm raised near forehead/side, fingers extended, gentle wave or outward salute.",
        "non_manual_note": "Friendly facial expression / slight nod.",
    },
    {
        "label": "NAMASTE",
        "category": "Greetings",
        "sign_type": "static",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Both palms pressed neatly together at chest height.",
        "non_manual_note": "Gentle head bow optional.",
    },
    {
        "label": "WELCOME",
        "category": "Greetings",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Open palm extended outward sweeping smoothly inward toward the torso.",
        "non_manual_note": "Warm expression.",
    },
    {
        "label": "BYE",
        "category": "Greetings",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Open palm facing forward with gentle side-to-side wave.",
        "non_manual_note": "Hand-only motion.",
    },
    # 2. Common Responses
    {
        "label": "YES",
        "category": "Common Responses",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": True,
        "reference_source": "Signa Baseline + ISLRTC Standard Lexicon",
        "how_to_sign": "Closed fist held upright, nodding forward at the wrist.",
        "non_manual_note": "Head nod reinforces affirmative meaning in ISL.",
    },
    {
        "label": "NO",
        "category": "Common Responses",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": True,
        "reference_source": "Signa Baseline + ISLRTC Standard Lexicon",
        "how_to_sign": "Index and middle fingers tapping against thumb or side-to-side shake.",
        "non_manual_note": "Slight head shake accompanies negation in ISL.",
    },
    {
        "label": "THANK_YOU",
        "category": "Common Responses",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": True,
        "reference_source": "Signa Baseline + ISLRTC Standard Lexicon",
        "how_to_sign": "Flat fingertips touching chin/lips and moving smoothly forward.",
        "non_manual_note": "Chin/face location + warm slight nod in full ISL.",
    },
    {
        "label": "PLEASE",
        "category": "Common Responses",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": True,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Flat open palm placed near chest making a smooth circular motion.",
        "non_manual_note": "Body/chest proximity matters; upper-body pose helps disambiguate.",
    },
    {
        "label": "SORRY",
        "category": "Common Responses",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": True,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Closed fist moving in a small circle over the chest.",
        "non_manual_note": "Apologetic facial expression & chest reference.",
    },
    # 3. Everyday Communication
    {
        "label": "HELP",
        "category": "Everyday Communication",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Closed fist resting on opposite open flat palm, lifting upward together.",
        "non_manual_note": "Requires two-hand landmarks.",
    },
    {
        "label": "I_ME",
        "category": "Everyday Communication",
        "sign_type": "static",
        "hands": "1-Hand",
        "requires_non_manual": True,
        "reference_source": "ISLRTC Standard Lexicon",
        "how_to_sign": "Index finger pointing cleanly toward the center of the chest.",
        "non_manual_note": "Upper-body chest reference helpful in continuous ISL.",
    },
    {
        "label": "YOU",
        "category": "Everyday Communication",
        "sign_type": "static",
        "hands": "1-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC Standard Lexicon",
        "how_to_sign": "Index finger pointing straight forward toward the viewer.",
        "non_manual_note": "Hand-only pose.",
    },
    {
        "label": "NAME",
        "category": "Everyday Communication",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Both two-finger ('H') hands tapping once perpendicular in front of the torso.",
        "non_manual_note": "Requires two-hand landmarks.",
    },
    {
        "label": "STOP",
        "category": "Everyday Communication",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC Standard Lexicon",
        "how_to_sign": "Flat dominant hand edge striking firmly onto the opposite open palm.",
        "non_manual_note": "Requires two-hand landmarks.",
    },
    # 4. Family and Relationships
    {
        "label": "FAMILY",
        "category": "Family and Relationships",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Both curved hands sweeping outward to form a horizontal circle meeting in front.",
        "non_manual_note": "Requires two-hand landmarks.",
    },
    {
        "label": "FRIEND",
        "category": "Family and Relationships",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Both index fingers hooked/interlocked together gently.",
        "non_manual_note": "Requires two-hand landmarks.",
    },
    {
        "label": "MOTHER",
        "category": "Family and Relationships",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": True,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Fingers lightly touching/tapping near nose/cheek ring area per ISL regional convention.",
        "non_manual_note": "Facial placement near nose/chin distinguishes family signs; verify with local ISLRTC entry.",
    },
    {
        "label": "FATHER",
        "category": "Family and Relationships",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": True,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Extended hand near upper lip/forehead zone per ISL standard lexicon.",
        "non_manual_note": "Facial reference required for disambiguation; verify exact regional form.",
    },
    # 5. Food and Drinks
    {
        "label": "WATER",
        "category": "Food and Drinks",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": True,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Index, middle, and ring fingers extended ('W' shape) tapping lightly near chin/lips.",
        "non_manual_note": "Mouth/chin reference in full ISL.",
    },
    {
        "label": "FOOD",
        "category": "Food and Drinks",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": True,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Fingertips gathered together moving smoothly toward the mouth.",
        "non_manual_note": "Mouth proximity helps distinguish from similar gestures.",
    },
    {
        "label": "HOME",
        "category": "Food and Drinks",
        "sign_type": "static",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Both flat hands angled together with fingertips meeting like a roof peak.",
        "non_manual_note": "Requires two-hand landmarks.",
    },
    # 6. Education
    {
        "label": "SCHOOL",
        "category": "Education",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Two flat palms clapping gently twice in front of the torso.",
        "non_manual_note": "Requires two-hand landmarks.",
    },
    {
        "label": "BOOK",
        "category": "Education",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Both flat palms pressed together and opening outward like pages of a book.",
        "non_manual_note": "Requires two-hand landmarks.",
    },
    {
        "label": "TEACHER",
        "category": "Education",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": True,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Both hands near temples/shoulders moving outward followed by person marker.",
        "non_manual_note": "Head/upper-body pose improves robustness.",
    },
    # 7. Numbers
    {
        "label": "ONE",
        "category": "Numbers",
        "sign_type": "static",
        "hands": "1-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC Standard Numerals",
        "how_to_sign": "Index finger extended straight upward while remaining fingers curl gently into palm.",
        "non_manual_note": "Hand-only static shape.",
    },
    {
        "label": "TWO",
        "category": "Numbers",
        "sign_type": "static",
        "hands": "1-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC Standard Numerals",
        "how_to_sign": "Index and middle fingers extended clearly upward in a 'V' shape.",
        "non_manual_note": "Hand-only static shape.",
    },
    {
        "label": "THREE",
        "category": "Numbers",
        "sign_type": "static",
        "hands": "1-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC Standard Numerals",
        "how_to_sign": "Index, middle, and ring fingers extended upward with thumb holding pinky.",
        "non_manual_note": "Hand-only static shape.",
    },
    {
        "label": "FIVE",
        "category": "Numbers",
        "sign_type": "static",
        "hands": "1-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC Standard Numerals",
        "how_to_sign": "All five fingers clearly extended and spread slightly.",
        "non_manual_note": "Static hold helps separate from waving HELLO.",
    },
    # 8. Time and Dates
    {
        "label": "TODAY",
        "category": "Time and Dates",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Both palms/fingers dropping slightly downward twice in front of torso ('now/today').",
        "non_manual_note": "Temporal downward repetition matters.",
    },
    {
        "label": "TOMORROW",
        "category": "Time and Dates",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": True,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Closed thumb/index hand sweeping forward from cheek/side.",
        "non_manual_note": "Cheek/head space distinguishes past vs future time.",
    },
    {
        "label": "TIME",
        "category": "Time and Dates",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Dominant index finger tapping the wrist area of the opposite hand.",
        "non_manual_note": "Requires two-hand inter-wrist contact geometry.",
    },
    # 9. Directions
    {
        "label": "LEFT",
        "category": "Directions",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC Standard Lexicon",
        "how_to_sign": "Flat hand/index pointing or sweeping cleanly toward signer's left.",
        "non_manual_note": "Consistent mirrored/non-mirrored orientation recommended.",
    },
    {
        "label": "RIGHT",
        "category": "Directions",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC Standard Lexicon",
        "how_to_sign": "Flat hand/index pointing or sweeping cleanly toward signer's right.",
        "non_manual_note": "Consistent camera orientation recommended.",
    },
    # 10. Emotions
    {
        "label": "GOOD",
        "category": "Emotions",
        "sign_type": "static",
        "hands": "1-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Thumb raised cleanly upright with remaining fingers curled.",
        "non_manual_note": "Positive expression reinforces meaning.",
    },
    {
        "label": "BAD",
        "category": "Emotions",
        "sign_type": "static",
        "hands": "1-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Thumb pointing downward or pinky extended tilting down.",
        "non_manual_note": "Negative expression reinforces meaning.",
    },
    {
        "label": "HAPPY",
        "category": "Emotions",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": True,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Both open palms brushing lightly upward along the chest with smiling expression.",
        "non_manual_note": "Smile + chest landmarks strongly improve disambiguation.",
    },
    # 11. Common Questions
    {
        "label": "WHAT",
        "category": "Common Questions",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": True,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Both open palms turning outward/upward side-to-side.",
        "non_manual_note": "Furrowed brows / questioning facial cue is an ISL grammatical marker.",
    },
    {
        "label": "WHERE",
        "category": "Common Questions",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": True,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Raised index finger waving gently left and right.",
        "non_manual_note": "Questioning eyebrow cue used in full ISL.",
    },
    {
        "label": "MORE",
        "category": "Common Questions",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Fingertips of both hands pinched together and tapped repeatedly.",
        "non_manual_note": "Requires two-hand landmarks.",
    },
    # 12. Common Actions
    {
        "label": "COME",
        "category": "Common Actions",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Index finger or open hand beckoning steadily inward toward yourself.",
        "non_manual_note": "Hand-only motion.",
    },
    {
        "label": "GO",
        "category": "Common Actions",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Index finger sweeping forward away from the body.",
        "non_manual_note": "Hand-only motion.",
    },
    {
        "label": "WAIT",
        "category": "Common Actions",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Both open palms held upward with fingers slightly wiggling.",
        "non_manual_note": "Requires two-hand landmarks.",
    },
    {
        "label": "WORK",
        "category": "Common Actions",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "ISLRTC / INCLUDE Standard Lexicon",
        "how_to_sign": "Both hands in fists with dominant wrist tapping the back of the base fist.",
        "non_manual_note": "Requires two-hand landmarks.",
    },
    {
        "label": "OKAY",
        "category": "Common Responses",
        "sign_type": "dynamic",
        "hands": "1-Hand",
        "requires_non_manual": False,
        "reference_source": "INCLUDE Standard Lexicon (CC BY 4.0)",
        "how_to_sign": "Thumb raised upward or crisp OK/Alright hand gesture.",
        "non_manual_note": "Hand-only motion.",
    },
    {
        "label": "HOSPITAL",
        "category": "Places",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "INCLUDE Standard Lexicon (CC BY 4.0)",
        "how_to_sign": "Cross sign traced over the shoulder/arm or hand tapping temple/wrist context.",
        "non_manual_note": "Upper-body context helps disambiguate.",
    },
    {
        "label": "MARKET",
        "category": "Places",
        "sign_type": "dynamic",
        "hands": "2-Hand",
        "requires_non_manual": False,
        "reference_source": "INCLUDE Standard Lexicon (CC BY 4.0)",
        "how_to_sign": "Two open hands oscillating cleanly in front of the torso.",
        "non_manual_note": "Requires two-hand landmarks.",
    },
]

DEFAULT_GESTURES: List[str] = [str(item["label"]) for item in ISL_GESTURE_CATALOG]


def get_catalog_entry(label: str) -> Dict[str, object]:
    """Return verified catalog metadata for a normalized ISL sign label, or empty dict."""
    target = str(label or "").strip().upper().replace(" ", "_")
    for item in ISL_GESTURE_CATALOG:
        if str(item["label"]) == target:
            return dict(item)
    return {}

# Performance & real-time frame-skip defaults
DEFAULT_LANDMARK_STRIDE = 2  # Extract landmarks every N captured frames (smooth preview)
DEFAULT_INFERENCE_STRIDE = 2  # Run compiled inference every N valid frames (fast response)
DEFAULT_DISPLAY_FPS = 30  # Target UI frame poll cap

# Prediction stability & anti-duplicate defaults
REJECT_CLASS_LABEL = "_NONE_"
REJECT_LABELS = {REJECT_CLASS_LABEL, "_UNKNOWN_", "NONE", "BACKGROUND"}


def is_reject_label(label: Optional[str]) -> bool:
    """Return True if label is an internal non-sign / idle rejection class."""
    return str(label or "").strip().upper() in REJECT_LABELS


DEFAULT_CONFIDENCE_THRESHOLD = 0.80
DEFAULT_MARGIN_THRESHOLD = 0.25
DEFAULT_SMOOTHING_WINDOW = 3
DEFAULT_STABILITY_FRAMES = 3
DEFAULT_COOLDOWN_SECONDS = 1.2
DEFAULT_REQUIRE_RELEASE_BEFORE_REPEAT = True
MAX_CONSECUTIVE_NO_HAND_FRAMES = 6

# Camera defaults
DEFAULT_CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Product metadata
PRODUCT_NAME = "Signa – Sign Language Recognition"
PRODUCT_SHORT_NAME = "Signa"
PRODUCT_TAGLINE = "Breaking Communication Barriers Through AI"
PRODUCT_DESCRIPTION = (
    "An intelligent computer vision platform that recognizes hand gestures "
    "through a webcam and converts them into readable text."
)

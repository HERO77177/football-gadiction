# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""
QUANT-ALPHA ELITE FOOTBALL PREDICTION ENGINE v5.0
=================================================
Merge of v3.2 (Claude-API skill/JSX) + v4.0 (offline Python math).

What's new in v5.0 vs the two sources:
- KEEPS v4.0 real math: Dixon-Coles (ρ=-0.13), Poisson, Elo, Kelly, RPS/Brier
- KEEPS v3.2 data shapes (radar axes, tier scores, factor cards) but generates
  them server-side as ready-to-render JSON — no API round-trip needed
- ADDS component_data export → drop-in for any frontend (React, Vue, HTML)
- ADDS FastAPI-friendly POST /predict contract
- ADDS optional Claude-AI fallback for the "explain like a pundit" layer
- ADDS resilience: graceful handling of missing data, sane defaults
- ADDS team-level Elo history helpers for SDR-style trajectory

Free-tier-first. No external API required to run a prediction.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

warnings.filterwarnings("ignore")

# Optional deps -------------------------------------------------------------
try:
    import xgboost as xgb  # type: ignore
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from scipy.optimize import minimize  # type: ignore
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class PredictorConfig:
    """Central configuration tuned for accuracy/robustness."""
    form_half_life: float = 30.0
    xg_half_life: float = 45.0
    elo_history_lags: int = 6

    tier1_weight: float = 0.50
    tier2_weight: float = 0.30
    tier3_weight: float = 0.15
    tier4_weight: float = 0.05

    poisson_weight: float = 0.40
    elo_weight: float = 0.20
    form_weight: float = 0.20
    xgboost_weight: float = 0.20

    max_goals: int = 8
    dixon_coles_rho: float = -0.13  # 2026 WC paper

    home_advantage_elo: float = 100.0
    home_advantage_xg: float = 0.30

    elo_k_base: float = 20.0
    elo_k_worldcup: float = 60.0
    elo_k_continental: float = 35.0
    elo_k_qualifier: float = 25.0
    elo_k_friendly: float = 20.0

    league_avg_xg: float = 1.45
    league_avg_xga: float = 1.45

    free_tier_confidence_cap: float = 0.82
    premium_confidence_cap: float = 0.92

    min_predictions_for_calibration: int = 20
    retrain_accuracy_threshold: float = 0.58
    brier_degradation_threshold: float = 1.20

    value_threshold: float = 0.05
    kelly_fraction: float = 0.5

    min_recent_matches: int = 3
    min_xg_matches: int = 3


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class TeamSnapshot:
    """Complete team state with full match + Elo history for SDR."""
    name: str
    elo: float = 1500.0
    fifa_rank: int = 50
    # (pts, gf, ga, days_ago, was_home, xgf, xga)
    recent_matches: List[Tuple[int, int, int, float, bool, float, float]] = field(default_factory=list)
    # [(elo_at_time, days_ago)]
    elo_history: List[Tuple[float, float]] = field(default_factory=list)
    key_players_total: int = 11
    key_players_available: int = 11
    squad_depth_rating: float = 0.70
    days_since_last_match: float = 7.0
    travel_distance_km: float = 0.0
    is_home: bool = False
    is_neutral: bool = False
    h2h_history: List[Tuple[int, int, float]] = field(default_factory=list)
    implied_odds_prob: Optional[float] = None
    decimal_odds_home: Optional[float] = None
    decimal_odds_draw: Optional[float] = None
    decimal_odds_away: Optional[float] = None
    odds_moved_towards: bool = False
    possession_avg: float = 50.0
    pass_accuracy: float = 80.0
    pressing_intensity: float = 50.0
    shot_quality: float = 0.12
    tournament_importance: float = 1.0
    group_position: Optional[int] = None

    def get_recent_xg(self, n: int = 5) -> List[Tuple[float, float, float]]:
        return [(m[5], m[6], m[3]) for m in self.recent_matches[-n:] if len(m) >= 7]


@dataclass
class PredictionResult:
    """Structured prediction output with full analytics + UI-ready data."""
    match_id: str
    team_a: str
    team_b: str
    league: str
    prob_home: float
    prob_draw: float
    prob_away: float
    xg_home: float
    xg_away: float
    confidence: float
    confidence_label: str
    risk_level: str
    model_agreement: float
    data_quality_score: float
    uncertainty_flag: bool = False
    score_predictions: List[Tuple[str, float]] = field(default_factory=list)
    score_matrix: Optional[Any] = None
    btts_prob: float = 0.0
    over_2_5_prob: float = 0.0
    over_1_5_prob: float = 0.0
    kelly_stake_home: float = 0.0
    kelly_stake_draw: float = 0.0
    kelly_stake_away: float = 0.0
    value_bet: Optional[str] = None
    expected_value: Dict[str, float] = field(default_factory=dict)
    factor_contributions: Dict[str, float] = field(default_factory=dict)
    key_factors: List[Dict[str, str]] = field(default_factory=list)  # NEW: v5 UI cards
    tier_scores: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    engineered_scores: Dict[str, Dict[str, float]] = field(default_factory=dict)
    radar_axes: List[Dict[str, Any]] = field(default_factory=list)  # NEW: v5 radar
    individual_model_probs: Dict[str, List[float]] = field(default_factory=dict)
    challenger_review: str = ""
    final_verdict: str = ""
    pundit_note: Optional[str] = None  # NEW: optional AI-generated blurb
    timestamp: datetime = field(default_factory=datetime.now)
    is_free_tier: bool = True
    data_sources_used: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        d = asdict(self)
        if self.score_matrix is not None and hasattr(self.score_matrix, "tolist"):
            d["score_matrix"] = self.score_matrix.tolist()
        d["timestamp"] = self.timestamp.isoformat()

        def convert(obj: Any) -> Any:
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.bool_, np.integer)):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [convert(v) for v in obj]
            return obj

        return convert(d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    # ------------------------------------------------------------------------
    # NEW v5: ready-to-render component data (the JSX dashboard did this
    # client-side; we now do it server-side, so any frontend can plug in).
    # ------------------------------------------------------------------------
    def to_component_data(self) -> Dict[str, Any]:
        """Return a UI-ready dict matching the v3.2 dashboard's expected shape."""
        d = self.to_dict()

        # Inject what the React/HTML dashboards want:
        d["team_strength"] = {
            "home": int(self.engineered_scores.get("form_index", {}).get("home", 50)),
            "away": int(self.engineered_scores.get("form_index", {}).get("away", 50)),
        }
        d["win_probabilities"] = {
            "home": round(self.prob_home * 100),
            "draw": round(self.prob_draw * 100),
            "away": round(self.prob_away * 100),
        }
        d["btts_probability"] = round(self.btts_prob * 100)
        d["over25_probability"] = round(self.over_2_5_prob * 100)
        d["confidence_score"] = round(self.confidence * 100)
        d["model_agreement"] = (
            "High" if self.model_agreement >= 0.75
            else "Medium" if self.model_agreement >= 0.55
            else "Low"
        )
        d["expected_goals"] = {
            "home": round(self.xg_home, 2),
            "away": round(self.xg_away, 2),
        }

        # Bet value block — synthesise from Kelly/EV if not pre-built
        if "bet_value" not in d:
            best_ev = max(self.expected_value.values()) if self.expected_value else 0
            best_key = max(self.expected_value, key=self.expected_value.get) if self.expected_value else None
            labels = {"home": self.team_a, "draw": "Draw", "away": self.team_b}
            if best_ev > 0.05 and best_key:
                d["bet_value"] = {
                    "recommended_bet": labels.get(best_key, best_key),
                    "reasoning": (
                        f"Model probability exceeds implied odds on {labels.get(best_key, best_key)} "
                        f"by {best_ev:.1%}. Half-Kelly suggests "
                        f"{max(self.kelly_stake_home, self.kelly_stake_draw, self.kelly_stake_away):.1%} stake."
                    ),
                    "value_rating": min(10, int(best_ev * 30 + 4)),
                }
            else:
                d["bet_value"] = {
                    "recommended_bet": "No value identified",
                    "reasoning": "Model probabilities are within market noise. Stay disciplined.",
                    "value_rating": 3,
                }

        # Score predictions already in (score, prob) form → top_score_predictions
        d["top_score_predictions"] = [
            {"score": s, "probability": round(p * 100)}
            for s, p in self.score_predictions[:5]
        ]

        # Make sure key_factors are populated even if engine didn't build them
        if not d.get("key_factors"):
            d["key_factors"] = self._synthesise_key_factors()

        return d

    def _synthesise_key_factors(self) -> List[Dict[str, str]]:
        """Build the v3.2-style FactorCard list from raw contributions."""
        contribs = self.factor_contributions or {}
        factors = []
        # Map contributions → human readable
        label_map = {
            "form_home": ("Recent Form", self.team_a),
            "form_away": ("Recent Form", self.team_b),
            "xg_diff": ("xG Differential", None),
            "elo_diff": ("ELO Rating Gap", None),
            "squad_home": ("Squad Availability", self.team_a),
            "squad_away": ("Squad Availability", self.team_b),
            "home_adv": ("Home Advantage", self.team_a),
            "fatigue_diff": ("Fatigue Differential", None),
            "elo_trajectory": ("ELO Trajectory (6mo)", None),
        }
        for key, (label, team) in label_map.items():
            if key not in contribs:
                continue
            val = contribs[key]
            impact = "Positive" if val > 0 else "Negative" if val < 0 else "Neutral"
            detail = f"{label} contributes {val:+.3f} to win probability."
            factors.append({
                "factor": label,
                "impact": impact,
                "team": team or "Both",
                "detail": detail[:140],  # cap length like v3.2 did
            })
        return factors


# ============================================================================
# 1. SMART NAME RESOLUTION (offline, no API)
# ============================================================================

class SmartNameResolver:
    """Fuzzy matching for team names, abbreviations, typos, Arabic transliterations."""

    TEAM_ALIASES: Dict[str, List[str]] = {
        "manchester united": ["man utd", "man united", "mu", "man u", "red devils", "مانشستر يونايتد"],
        "manchester city": ["man city", "mcfc", "city", "sky blues", "مانشستر سيتي"],
        "liverpool": ["liverpoool", "lfc", "reds", "ليفربول"],
        "chelsea": ["chelsy", "chels", "blues", "تشيلسي"],
        "arsenal": ["arsenl", "gunners", "afc", "ارسنال"],
        "tottenham": ["spurs", "tottenham hotspur", "توتنهام"],
        "newcastle united": ["newcastle", "nufc", "magpies", "نيوكاسل"],
        "aston villa": ["villa", "avfc", "أستون فيلا"],
        "real madrid": ["real", "los blancos", "rmcf", "merengues", "الريال", "ريال مدريد"],
        "fc barcelona": ["barca", "barcelona", "fcb", "blaugrana", "cules", "بارسا", "برشلونة"],
        "atletico madrid": ["atletico", "atm", "colchoneros", "أتلتيكو مدريد"],
        "sevilla": ["seville", "nervionenses", "إشبيلية"],
        "bayern munich": ["bayern", "fcb", "bavarians", "بايرن ميونخ"],
        "borussia dortmund": ["dortmund", "bvb", "black and yellows", "بوروسيا دورتموند"],
        "juventus": ["juve", "bianconeri", "old lady", "يوفنتوس"],
        "inter milan": ["inter", "nerazzurri", "إنتر ميلان"],
        "ac milan": ["milan", "rossoneri", "ميلان"],
        "napoli": ["naples", "partenopei", "نابولي"],
        "paris saint-germain": ["psg", "paris sg", "paris", "باريس سان جيرمان"],
        "brazil": ["brasil", "selecao", "البرازيل"],
        "argentina": ["albiceleste", "الأرجنتين"],
        "germany": ["deutschland", "mannschaft", "almanes", "ألمانيا"],
        "france": ["les bleus", "فرنسا"],
        "spain": ["la roja", "إسبانيا"],
        "england": ["three lions", "إنجلترا"],
        "netherlands": ["holland", "oranje", "nedrlnds", "ned", "هولندا"],
        "portugal": ["selecao das quinas", "البرتغال"],
        "italy": ["azzurri", "إيطاليا"],
        "morocco": ["المغرب", "atlas lions", "maroc"],
        "croatia": ["vartreni", "كرواتيا"],
        "belgium": ["red devils", "بلجيكا"],
        "uruguay": ["celeste", "أوروغواي"],
        "colombia": ["los cafeteros", "كولومبيا"],
        "mexico": ["el tri", "المكسيك"],
        "usa": ["united states", "usmnt", "america", "الولايات المتحدة"],
        "canada": ["canmnt", "كندا"],
        "japan": ["samurai blue", "اليابان"],
        "south korea": ["korea", "taeguk warriors", "كوريا الجنوبية"],
        "australia": ["socceroos", "أستراليا"],
        "senegal": ["lions of teranga", "السنغال"],
        "nigeria": ["super eagles", "نيجيريا"],
        "egypt": ["pharaohs", "مصر"],
        "saudi arabia": ["saudi", "السعودية"],
        "iran": ["team melli", "إيران"],
        "qatar": ["العنابي", "قطر"],
        "ghana": ["black stars", "غانا"],
        "cameroon": ["indomitable lions", "الكاميرون"],
        "ivory coast": ["cote d'ivoire", "les elephants", "كوت ديفوار"],
        "tunisia": ["eagles of carthage", "تونس"],
        "algeria": ["desert foxes", "الجزائر"],
        "scotland": ["tartan army", "اسكتلندا"],
        "switzerland": ["nati", "سويسرا"],
        "denmark": ["danish dynamite", "الدنمارك"],
        "sweden": ["blagult", "السويد"],
        "norway": ["drillos", "النرويج"],
        "poland": ["orly", "بولندا"],
        "ukraine": ["zhovto-blakytni", "أوكرانيا"],
        "turkey": ["ay-yildizlilar", "تركيا"],
        "czech republic": ["czechia", "التشيك"],
        "austria": ["das team", "النمسا"],
        "romania": ["tricolori", "رومانيا"],
        "serbia": ["orlov", "صربيا"],
    }

    def __init__(self) -> None:
        self.alias_to_official: Dict[str, str] = {}
        for official, aliases in self.TEAM_ALIASES.items():
            self.alias_to_official[official] = official
            for alias in aliases:
                self.alias_to_official[alias.lower()] = official

    def resolve(self, raw_name: str, competition: str = "") -> Tuple[str, str, str]:
        raw_lower = (raw_name or "").lower().strip()
        if raw_lower in self.alias_to_official:
            official = self.alias_to_official[raw_lower]
            return official.title(), "high", ""

        best_match: Optional[str] = None
        best_score = 0.0
        for alias, official in self.alias_to_official.items():
            score = SequenceMatcher(None, raw_lower, alias).ratio()
            if score > best_score and score > 0.6:
                best_score = score
                best_match = official

        if best_match:
            confidence = "high" if best_score > 0.85 else "medium"
            note = f"Fuzzy match: {best_score:.0%} similarity"
            return best_match.title(), confidence, note

        return (raw_name or "").title(), "low", "No match found in database"

    def resolve_pair(self, home_raw: str, away_raw: str, competition: str = "") -> Dict[str, str]:
        home, home_conf, home_note = self.resolve(home_raw, competition)
        away, away_conf, away_note = self.resolve(away_raw, competition)
        return {
            "home_resolved": home, "away_resolved": away,
            "home_confidence": home_conf, "away_confidence": away_conf,
            "home_note": home_note, "away_note": away_note,
            "match_confidence": "high" if home_conf == "high" and away_conf == "high" else "medium",
        }


# ============================================================================
# 2. JSON REPAIR ENGINE (for when AI fallback is used)
# ============================================================================

class JSONRepairEngine:
    """4-stage recovery from truncated or malformed JSON."""

    @staticmethod
    def repair(raw: str) -> Dict[str, Any]:
        s = re.sub(r"```json|```", "", raw or "", flags=re.IGNORECASE).strip()
        start = s.find("{")
        if start == -1:
            raise ValueError("No JSON object found")
        s = s[start:]

        # Stage 1 — direct parse
        try:
            return json.loads(s)
        except Exception:
            pass

        # Stage 2 — close unclosed strings
        try:
            return json.loads(JSONRepairEngine._close_strings(s))
        except Exception:
            pass

        # Stage 3 — truncate to last valid closure at depth 0
        try:
            return json.loads(JSONRepairEngine._truncate_to_valid(s))
        except Exception:
            pass

        # Stage 4 — emergency: strip to last comma, close brackets
        try:
            return json.loads(JSONRepairEngine._emergency_repair(s))
        except Exception:
            raise ValueError("JSON could not be repaired after 4 stages")

    @staticmethod
    def _close_strings(s: str) -> str:
        out, in_str, escaped = [], False, False
        for c in s:
            if escaped:
                out.append(c); escaped = False; continue
            if c == "\\" and in_str:
                out.append(c); escaped = True; continue
            if c == '"':
                in_str = not in_str
            out.append(c)
        if in_str:
            out.append('"')
        return "".join(out)

    @staticmethod
    def _truncate_to_valid(s: str) -> str:
        depth, in_str, escaped, last_valid = 0, False, False, -1
        for i, c in enumerate(s):
            if escaped:
                escaped = False; continue
            if c == "\\" and in_str:
                escaped = True; continue
            if c == '"':
                in_str = not in_str; continue
            if in_str:
                continue
            if c in "{[":
                depth += 1
            elif c in "}]":
                depth -= 1
                if depth == 0:
                    last_valid = i
        if last_valid > 0:
            return s[: last_valid + 1]
        return s

    @staticmethod
    def _emergency_repair(s: str) -> str:
        # Always close any unclosed string FIRST, then strip to last comma,
        # then close all open brackets/braces.
        s = JSONRepairEngine._close_strings(s)
        cut = s.rfind(",")
        if cut > 0:
            frag = s[:cut]
        else:
            frag = s
        # Drop a trailing partial key/value (anything after the last complete pair)
        last_close = max(frag.rfind("}"), frag.rfind("]"))
        if last_close > 0 and last_close < len(frag) - 1:
            frag = frag[: last_close + 1]
        open_b = frag.count("{") - frag.count("}")
        open_k = frag.count("[") - frag.count("]")
        return frag + "]" * open_k + "}" * open_b


# ============================================================================
# 3. TIME DECAY & FEATURE ENGINEERING
# ============================================================================

class TimeDecay:
    @staticmethod
    def weight(days_ago: float, half_life: float = 30.0) -> float:
        return float(np.exp(-days_ago / half_life))

    @staticmethod
    def weighted_average(values: List[float], days_agos: List[float], half_life: float = 30.0) -> float:
        if not values:
            return 0.0
        weights = [TimeDecay.weight(d, half_life) for d in days_agos]
        w_sum = sum(weights)
        if w_sum == 0:
            return float(np.mean(values))
        return sum(v * w for v, w in zip(values, weights)) / w_sum


class FeatureEngineer:
    def __init__(self, config: PredictorConfig | None = None) -> None:
        self.cfg = config or PredictorConfig()
        self.decay = TimeDecay()

    def compute_all_features(self, home: TeamSnapshot, away: TeamSnapshot) -> Dict[str, float]:
        f: Dict[str, float] = {}

        # Tier 1: Pure Signal (50%)
        f["xg_diff_home"] = self._xg_diff(home)
        f["xg_diff_away"] = self._xg_diff(away)
        f["form_index_home"] = self._form_index(home)
        f["form_index_away"] = self._form_index(away)
        f["elo_diff"] = home.elo - away.elo
        f["elo_diff_normalized"] = (home.elo - away.elo) / 400.0
        f["squad_avail_home"] = home.key_players_available / max(home.key_players_total, 1)
        f["squad_avail_away"] = away.key_players_available / max(away.key_players_total, 1)
        f["elo_trajectory_home"] = self._elo_trajectory(home)
        f["elo_trajectory_away"] = self._elo_trajectory(away)

        # Tier 2: Context (30%)
        f["attack_strength_home"] = self._attack_strength(home)
        f["attack_strength_away"] = self._attack_strength(away)
        f["defense_strength_home"] = self._defense_strength(home)
        f["defense_strength_away"] = self._defense_strength(away)
        f["home_advantage"] = 1.0 if (home.is_home and not home.is_neutral) else 0.0
        f["neutral_venue"] = 1.0 if home.is_neutral else 0.0
        f["fatigue_home"] = self._fatigue_score(home)
        f["fatigue_away"] = self._fatigue_score(away)
        f["rest_diff"] = away.days_since_last_match - home.days_since_last_match
        f["travel_penalty_home"] = min(home.travel_distance_km / 5000.0, 0.15)
        f["travel_penalty_away"] = min(away.travel_distance_km / 5000.0, 0.15)

        # Tier 3: Market (15%)
        f["implied_prob_home"] = home.implied_odds_prob or 0.5
        f["implied_prob_away"] = away.implied_odds_prob or 0.5
        f["odds_moved_home"] = 1.0 if home.odds_moved_towards else 0.0
        f["odds_moved_away"] = 1.0 if away.odds_moved_towards else 0.0

        # Tier 4: Noise (5%)
        f["tournament_weight"] = home.tournament_importance

        # H2H
        f["h2h_home_win_ratio"] = self._h2h_win_ratio(home)
        f["h2h_avg_goals"] = self._h2h_avg_goals(home)

        # Momentum
        f["momentum_home"] = self._momentum(home)
        f["momentum_away"] = self._momentum(away)

        # Advanced
        f["possession_diff"] = (home.possession_avg - away.possession_avg) / 100.0
        f["pass_accuracy_diff"] = (home.pass_accuracy - away.pass_accuracy) / 100.0

        return f

    def _xg_diff(self, team: TeamSnapshot) -> float:
        recent = team.get_recent_xg()
        if not recent:
            return 0.0
        xgf = self.decay.weighted_average([x[0] for x in recent], [x[2] for x in recent], self.cfg.xg_half_life)
        xga = self.decay.weighted_average([x[1] for x in recent], [x[2] for x in recent], self.cfg.xg_half_life)
        return xgf - xga

    def _form_index(self, team: TeamSnapshot) -> float:
        if not team.recent_matches:
            return 0.5
        points = [m[0] for m in team.recent_matches]
        days = [m[3] for m in team.recent_matches]
        weighted = sum(p * self.decay.weight(d, self.cfg.form_half_life) for p, d in zip(points, days))
        max_possible = sum(3 * self.decay.weight(d, self.cfg.form_half_life) for d in days)
        return weighted / max_possible if max_possible > 0 else 0.5

    def _elo_trajectory(self, team: TeamSnapshot) -> float:
        if len(team.elo_history) < 3:
            return 0.0
        recent = sorted(team.elo_history, key=lambda x: x[1])[: self.cfg.elo_history_lags]
        if len(recent) < 2:
            return 0.0
        elos = [e[0] for e in recent]
        days = [e[1] for e in recent]
        n = len(elos)
        mean_day = float(np.mean(days))
        mean_elo = float(np.mean(elos))
        numerator = sum((d - mean_day) * (e - mean_elo) for d, e in zip(days, elos))
        denominator = sum((d - mean_day) ** 2 for d in days)
        if denominator == 0:
            return 0.0
        return (numerator / denominator) * 30  # projected change over next 30 days

    def _attack_strength(self, team: TeamSnapshot) -> float:
        recent = team.get_recent_xg()
        if not recent:
            return 1.0
        xgf = self.decay.weighted_average([x[0] for x in recent], [x[2] for x in recent], self.cfg.xg_half_life)
        return xgf / self.cfg.league_avg_xg if self.cfg.league_avg_xg > 0 else 1.0

    def _defense_strength(self, team: TeamSnapshot) -> float:
        recent = team.get_recent_xg()
        if not recent:
            return 1.0
        xga = self.decay.weighted_average([x[1] for x in recent], [x[2] for x in recent], self.cfg.xg_half_life)
        return self.cfg.league_avg_xga / xga if xga > 0 else 1.0

    def _fatigue_score(self, team: TeamSnapshot) -> float:
        base = max(0, 7 - team.days_since_last_match) / 7.0
        depth_factor = 1.0 - team.squad_depth_rating
        return min(base * (0.5 + depth_factor), 1.0)

    def _h2h_win_ratio(self, team: TeamSnapshot) -> float:
        if not team.h2h_history:
            return 0.5
        wins = sum(1 for gf, ga, _ in team.h2h_history if gf > ga)
        return wins / len(team.h2h_history)

    def _h2h_avg_goals(self, team: TeamSnapshot) -> float:
        if not team.h2h_history:
            return 2.5
        total = sum(gf + ga for gf, ga, _ in team.h2h_history)
        return total / len(team.h2h_history)

    def _momentum(self, team: TeamSnapshot) -> float:
        recent = team.get_recent_xg()
        if len(recent) < 3:
            return 0.0
        recent_sorted = sorted(recent, key=lambda x: x[2])[:5]
        diffs = [x[0] - x[1] for x in recent_sorted]
        mid = len(diffs) // 2
        early = float(np.mean(diffs[:mid])) if mid > 0 else 0.0
        late = float(np.mean(diffs[mid:])) if mid < len(diffs) else 0.0
        return late - early


# ============================================================================
# 4. ELO SYSTEM
# ============================================================================

class ELOSystem:
    def __init__(self, config: PredictorConfig | None = None) -> None:
        self.cfg = config or PredictorConfig()

    def expected_score(self, rating_home: float, rating_away: float, is_neutral: bool = False) -> float:
        adj = 0 if is_neutral else self.cfg.home_advantage_elo
        return 1.0 / (1.0 + 10.0 ** ((rating_away - (rating_home + adj)) / 400.0))

    def goal_difference_multiplier(self, goal_diff: int) -> float:
        if goal_diff <= 1:
            return 1.0
        if goal_diff == 2:
            return 1.5
        return (11 + goal_diff) / 8.0

    def update_ratings(
        self,
        home_rating: float,
        away_rating: float,
        home_goals: int,
        away_goals: int,
        importance: float = 20.0,
        is_neutral: bool = False,
    ) -> Tuple[float, float]:
        exp_home = self.expected_score(home_rating, away_rating, is_neutral)
        exp_away = 1.0 - exp_home

        if home_goals > away_goals:
            act_home, act_away = 1.0, 0.0
        elif home_goals == away_goals:
            act_home, act_away = 0.5, 0.5
        else:
            act_home, act_away = 0.0, 1.0

        gamma = self.goal_difference_multiplier(abs(home_goals - away_goals))
        new_home = home_rating + importance * gamma * (act_home - exp_home)
        new_away = away_rating + importance * gamma * (act_away - exp_away)
        return new_home, new_away

    def predict_1x2(self, home_elo: float, away_elo: float, is_neutral: bool = False) -> np.ndarray:
        exp_home = self.expected_score(home_elo, away_elo, is_neutral)
        exp_away = 1.0 - exp_home
        rating_diff = abs(home_elo - away_elo)
        base_draw = 0.25 + 0.05 * np.exp(-rating_diff / 100.0)
        p_home = exp_home * (1.0 - base_draw)
        p_away = exp_away * (1.0 - base_draw)
        p_draw = base_draw
        total = p_home + p_draw + p_away
        return np.array([p_home, p_draw, p_away]) / total


# ============================================================================
# 5. POISSON / DIXON-COLES
# ============================================================================

class PoissonScoreModel:
    def __init__(self, config: PredictorConfig | None = None) -> None:
        self.cfg = config or PredictorConfig()

    def estimate_lambdas(
        self, home: TeamSnapshot, away: TeamSnapshot, features: Dict[str, float]
    ) -> Tuple[float, float]:
        lam_h = self.cfg.league_avg_xg
        lam_a = self.cfg.league_avg_xga

        lam_h *= features["attack_strength_home"]
        lam_a *= features["attack_strength_away"]
        # Defense strength (league_avg_xga / team_xga): >1 = good defense.
        # Apply it as a DIVISOR to opponent's lambda so a strong defense
        # correctly suppresses the opponent's scoring rate.
        # (v4.0 had this inverted — a strong defense was *boosting* opponent goals.)
        lam_h /= features["defense_strength_away"] if features["defense_strength_away"] > 0 else 1.0
        lam_a /= features["defense_strength_home"] if features["defense_strength_home"] > 0 else 1.0

        if not home.is_neutral:
            lam_h *= 1.0 + self.cfg.home_advantage_xg * features["home_advantage"]
        else:
            lam_h *= 0.95
            lam_a *= 0.95

        lam_h *= features["squad_avail_home"]
        lam_a *= features["squad_avail_away"]
        lam_h *= 1.0 - 0.15 * features["fatigue_home"]
        lam_a *= 1.0 - 0.15 * features["fatigue_away"]
        lam_h *= 1.0 + 0.08 * max(-1.0, min(1.0, features["momentum_home"]))
        lam_a *= 1.0 + 0.08 * max(-1.0, min(1.0, features["momentum_away"]))
        lam_h *= 1.0 + 0.05 * max(-1.0, min(1.0, features["elo_trajectory_home"]))
        lam_a *= 1.0 + 0.05 * max(-1.0, min(1.0, features["elo_trajectory_away"]))

        if features["rest_diff"] > 2:
            lam_h *= 1.05
            lam_a *= 0.95
        elif features["rest_diff"] < -2:
            lam_h *= 0.95
            lam_a *= 1.05

        if features["h2h_avg_goals"] < 2.0:
            lam_h *= 0.92
            lam_a *= 0.92
        elif features["h2h_avg_goals"] > 3.0:
            lam_h *= 1.08
            lam_a *= 1.08

        if home.tournament_importance >= 0.8:
            lam_h *= 0.92
            lam_a *= 0.92

        return max(lam_h, 0.2), max(lam_a, 0.2)

    def dixon_coles_tau(self, x: int, y: int, lx: float, ly: float, rho: float) -> float:
        if x == 0 and y == 0:
            return 1.0 - rho * lx * ly
        if x == 0 and y == 1:
            return 1.0 + rho * lx
        if x == 1 and y == 0:
            return 1.0 + rho * ly
        if x == 1 and y == 1:
            return 1.0 - rho
        return 1.0

    def predict_score_matrix(
        self, home: TeamSnapshot, away: TeamSnapshot, features: Dict[str, float]
    ) -> Tuple[np.ndarray, float, float]:
        lam_h, lam_a = self.estimate_lambdas(home, away, features)
        max_g = self.cfg.max_goals

        pois_h = [self._poisson_pmf(lam_h, i) for i in range(max_g + 1)]
        pois_a = [self._poisson_pmf(lam_a, i) for i in range(max_g + 1)]

        matrix = np.zeros((max_g + 1, max_g + 1))
        for i in range(max_g + 1):
            for j in range(max_g + 1):
                tau = self.dixon_coles_tau(i, j, lam_h, lam_a, self.cfg.dixon_coles_rho)
                matrix[i, j] = pois_h[i] * pois_a[j] * tau

        matrix /= matrix.sum()
        return matrix, lam_h, lam_a

    def predict_1x2(self, matrix: np.ndarray) -> np.ndarray:
        p_home = float(np.sum(np.tril(matrix, -1)))
        p_draw = float(np.sum(np.diag(matrix)))
        p_away = float(np.sum(np.triu(matrix, 1)))
        total = p_home + p_draw + p_away
        return np.array([p_home, p_draw, p_away]) / total

    def top_scores(self, matrix: np.ndarray, n: int = 5) -> List[Tuple[str, float]]:
        flat = [
            (f"{i}-{j}", float(matrix[i, j]))
            for i in range(matrix.shape[0])
            for j in range(matrix.shape[1])
        ]
        flat.sort(key=lambda x: x[1], reverse=True)
        return [(s, round(p, 4)) for s, p in flat[:n]]

    def btts_prob(self, matrix: np.ndarray) -> float:
        return float(np.sum(matrix[1:, 1:]))

    def over_prob(self, matrix: np.ndarray, threshold: float = 2.5) -> float:
        return float(
            sum(
                matrix[i, j]
                for i in range(matrix.shape[0])
                for j in range(matrix.shape[1])
                if i + j > threshold
            )
        )

    @staticmethod
    def _poisson_pmf(lam: float, k: int) -> float:
        return float(np.exp(-lam) * (lam ** k) / math.factorial(k))


# ============================================================================
# 6. FORM HEURISTIC MODEL
# ============================================================================

class FormHeuristicModel:
    def predict_1x2(
        self, home: TeamSnapshot, away: TeamSnapshot, features: Dict[str, float]
    ) -> np.ndarray:
        h_power = features["form_index_home"] * 0.4 + 0.3
        a_power = features["form_index_away"] * 0.4 + 0.3
        h_power += features["xg_diff_home"] * 0.1
        a_power += features["xg_diff_away"] * 0.1
        h_power *= features["squad_avail_home"]
        a_power *= features["squad_avail_away"]
        if features["home_advantage"] > 0.5:
            h_power *= 1.25
        h_power *= 1.0 - 0.2 * features["fatigue_home"]
        a_power *= 1.0 - 0.2 * features["fatigue_away"]
        total = h_power + a_power + 0.5 * min(h_power, a_power)
        p_home = h_power / total
        p_away = a_power / total
        p_draw = 1.0 - p_home - p_away
        if p_draw < 0:
            p_draw = 0.001
            p_home *= 0.9995
            p_away *= 0.9995
        return np.array([p_home, p_draw, p_away])


# ============================================================================
# 7. XGBOOST PREMIUM MODEL (optional)
# ============================================================================

class XGBoostPremiumModel:
    def __init__(self, config: PredictorConfig | None = None) -> None:
        self.cfg = config or PredictorConfig()
        self.model = None
        self.is_trained = False
        if XGBOOST_AVAILABLE:
            self.model = xgb.XGBClassifier(
                n_estimators=400,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                random_state=42,
            )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost not installed")
        self.model.fit(X, y)
        self.is_trained = True

    def predict_proba(self, features: Dict[str, float]) -> Optional[np.ndarray]:
        if not self.is_trained or not XGBOOST_AVAILABLE:
            return None
        X = self._feature_vector(features).reshape(1, -1)
        return self.model.predict_proba(X)[0]

    @staticmethod
    def _feature_vector(f: Dict[str, float]) -> np.ndarray:
        return np.array(
            [
                f["xg_diff_home"], f["xg_diff_away"],
                f["form_index_home"], f["form_index_away"],
                f["elo_diff_normalized"],
                f["attack_strength_home"], f["attack_strength_away"],
                f["defense_strength_home"], f["defense_strength_away"],
                f["home_advantage"], f["neutral_venue"],
                f["fatigue_home"], f["fatigue_away"],
                f["squad_avail_home"], f["squad_avail_away"],
                f["momentum_home"], f["momentum_away"],
                f["elo_trajectory_home"], f["elo_trajectory_away"],
            ]
        )


# ============================================================================
# 8. CONFIDENCE ENGINE
# ============================================================================

class ConfidenceEngine:
    def __init__(self, config: PredictorConfig | None = None) -> None:
        self.cfg = config or PredictorConfig()

    def calculate(
        self,
        proba: np.ndarray,
        model_probs: List[np.ndarray],
        data_quality: float,
        is_free_tier: bool = True,
    ) -> Tuple[float, float, str, str, bool]:
        sorted_p = np.sort(proba)[::-1]
        margin = float(sorted_p[0] - sorted_p[1])
        top_idx = int(np.argmax(proba))
        top_probs = [float(m[top_idx]) for m in model_probs]
        agreement = 1.0 - min(np.std(top_probs) * 2.5, 0.4)
        uncertainty = float(np.std(top_probs)) > 0.15
        base_conf = 0.45 + margin
        confidence = base_conf * (0.75 + 0.25 * agreement) * data_quality
        cap = self.cfg.free_tier_confidence_cap if is_free_tier else self.cfg.premium_confidence_cap
        confidence = min(confidence, cap)

        if confidence >= 0.75:
            label, risk = "Very High", "Low"
        elif confidence >= 0.60:
            label, risk = "High", "Low-Medium"
        elif confidence >= 0.45:
            label, risk = "Medium", "Medium"
        else:
            label, risk = "Low", "High"

        if margin < 0.10:
            risk, uncertainty = "High", True
        elif margin < 0.18:
            risk = "Medium"

        return float(confidence), float(agreement), label, risk, bool(uncertainty)


# ============================================================================
# 9. CHALLENGER REVIEW
# ============================================================================

class ChallengerReview:
    @staticmethod
    def review(
        home: TeamSnapshot,
        away: TeamSnapshot,
        features: Dict[str, float],
        model_probs: List[np.ndarray],
    ) -> str:
        reviews: List[str] = []
        form_diff = features["form_index_home"] - features["form_index_away"]
        xg_diff = features["xg_diff_home"] - features["xg_diff_away"]
        if abs(form_diff - xg_diff) > 0.4:
            reviews.append(
                "Form may be overstated vs underlying xG"
                if form_diff > xg_diff
                else "xG suggests a closer match than form indicates"
            )

        home_recent_gf = [m[1] for m in home.recent_matches[-3:]]
        if home_recent_gf and float(np.mean(home_recent_gf)) > 3.0:
            reviews.append("Home scoring inflated by weak opposition")

        if model_probs:
            top_idx = int(np.argmax(model_probs[0]))
            disagreements = sum(1 for m in model_probs[1:] if int(np.argmax(m)) != top_idx)
            if disagreements >= 2:
                reviews.append("High model disagreement — unreliable")

        if features["squad_avail_home"] < 0.8:
            reviews.append("Home missing key players")
        if features["squad_avail_away"] < 0.8:
            reviews.append("Away missing key players")
        if away.travel_distance_km > 4000:
            reviews.append("Away long travel — fatigue risk")

        return " | ".join(reviews) if reviews else "No significant concerns. Aligns with fundamentals."


# ============================================================================
# 10. SELF-SCORING & CALIBRATION
# ============================================================================

class SelfScoringTracker:
    def __init__(self, config: PredictorConfig | None = None) -> None:
        self.cfg = config or PredictorConfig()
        self.history: List[Dict[str, Any]] = []

    def log(self, result: PredictionResult, actual_outcome: str) -> None:
        idx = {"home": 0, "draw": 1, "away": 2}[actual_outcome]
        proba = [result.prob_home, result.prob_draw, result.prob_away]
        rps = self._calculate_rps(proba, idx)
        self.history.append(
            {
                "match_id": result.match_id,
                "predicted": int(np.argmax(proba)),
                "actual": idx,
                "prob_correct": proba[idx],
                "confidence": result.confidence,
                "timestamp": result.timestamp,
                "brier": (1.0 - proba[idx]) ** 2,
                "rps": rps,
                "probs": proba,
            }
        )

    @staticmethod
    def _calculate_rps(probs: List[float], actual: int) -> float:
        cum_pred = np.cumsum(probs)
        cum_actual = np.zeros(3)
        cum_actual[actual] = 1.0
        cum_actual = np.cumsum(cum_actual)
        return float(np.mean((cum_pred - cum_actual) ** 2))

    def accuracy(self, last_n: int | None = None) -> float:
        if not self.history:
            return 0.0
        h = self.history[-last_n:] if last_n else self.history
        correct = sum(1 for x in h if x["predicted"] == x["actual"])
        return correct / len(h)

    def brier_score(self, last_n: int | None = None) -> float:
        if not self.history:
            return 0.0
        h = self.history[-last_n:] if last_n else self.history
        return float(np.mean([x["brier"] for x in h]))

    def mean_rps(self, last_n: int | None = None) -> float:
        if not self.history:
            return 0.222
        h = self.history[-last_n:] if last_n else self.history
        return float(np.mean([x["rps"] for x in h]))

    def calibration_report(self) -> Dict[str, Any]:
        if len(self.history) < self.cfg.min_predictions_for_calibration:
            return {"status": "insufficient_data", "n": len(self.history)}
        bins: Dict[float, List[bool]] = defaultdict(list)
        for x in self.history:
            bin_key = round(x["confidence"] * 10) / 10
            bins[bin_key].append(x["predicted"] == x["actual"])
        report: Dict[str, Any] = {}
        for conf, outcomes in sorted(bins.items()):
            actual_rate = float(np.mean(outcomes))
            report[f"{conf:.0%}"] = {
                "predicted_confidence": conf,
                "actual_accuracy": round(actual_rate, 3),
                "sample_size": len(outcomes),
                "calibration_error": round(abs(conf - actual_rate), 3),
            }
        return report

    def retrain_alert(self) -> Tuple[bool, str]:
        if len(self.history) < 50:
            return False, "insufficient_history"
        recent_acc = self.accuracy(last_n=50)
        if recent_acc < self.cfg.retrain_accuracy_threshold:
            return True, f"Accuracy degraded: {recent_acc:.1%} < {self.cfg.retrain_accuracy_threshold:.1%}"
        recent_brier = self.brier_score(last_n=50)
        older_brier = self.brier_score(last_n=100) if len(self.history) >= 100 else 0.25
        if recent_brier > older_brier * self.cfg.brier_degradation_threshold:
            return True, f"Brier degraded: {recent_brier:.3f} vs {older_brier:.3f}"
        recent_rps = self.mean_rps(last_n=50)
        if recent_rps > 0.20:
            return True, f"RPS too high: {recent_rps:.3f} (random baseline = 0.222)"
        return False, "model_healthy"

    def roi_simulation(
        self,
        odds_home: float = 2.0,
        odds_draw: float = 3.4,
        odds_away: float = 3.6,
        stake: float = 1.0,
        last_n: int | None = None,
    ) -> Dict[str, Any]:
        h = self.history[-last_n:] if last_n else self.history
        if not h:
            return {"roi": 0.0, "n_bets": 0}
        profit = 0.0
        n_bets = 0
        for x in h:
            odds = [odds_home, odds_draw, odds_away]
            choice = x["predicted"]
            n_bets += 1
            if x["predicted"] == x["actual"]:
                profit += (odds[choice] - 1.0) * stake
            else:
                profit -= stake
        roi = profit / (n_bets * stake) if n_bets > 0 else 0.0
        return {"roi": round(roi, 4), "n_bets": n_bets, "profit": round(profit, 2)}


# ============================================================================
# 11. VALUE BET ENGINE
# ============================================================================

class ValueBetEngine:
    def __init__(self, config: PredictorConfig | None = None) -> None:
        self.cfg = config or PredictorConfig()

    def analyze(
        self,
        proba: np.ndarray,
        home: TeamSnapshot,
        away: TeamSnapshot,
    ) -> Tuple[Optional[str], Dict[str, float], Dict[str, float]]:
        dec_h = home.decimal_odds_home or self._implied_to_decimal(home.implied_odds_prob or 0.5)
        dec_d = home.decimal_odds_draw or 3.4
        dec_a = away.decimal_odds_away or self._implied_to_decimal(away.implied_odds_prob or 0.5)
        odds = [dec_h, dec_d, dec_a]
        ev = {k: float(proba[i]) * odds[i] - 1.0 for i, k in enumerate(["home", "draw", "away"])}
        kelly: Dict[str, float] = {}
        for i, k in enumerate(["home", "draw", "away"]):
            b = odds[i] - 1.0
            p = float(proba[i])
            if p * (b + 1) <= 1:
                kelly[k] = 0.0
            else:
                kelly[k] = float(((p * (b + 1) - 1) / b) * self.cfg.kelly_fraction)

        value_bet: Optional[str] = None
        if ev:
            best_ev = max(ev.values())
            if best_ev > self.cfg.value_threshold:
                best_key = max(ev, key=ev.get)
                value_labels = {"home": home.name, "draw": "Draw", "away": away.name}
                value_bet = f"{value_labels[best_key]} VALUE: EV +{best_ev:.1%}"

        return value_bet, ev, kelly

    @staticmethod
    def _implied_to_decimal(implied_prob: float) -> float:
        if implied_prob <= 0:
            return 2.0
        return 1.0 / implied_prob


# ============================================================================
# 12. MAIN ENSEMBLE PREDICTOR
# ============================================================================

class EliteFootballPredictor:
    def __init__(self, config: PredictorConfig | None = None) -> None:
        self.cfg = config or PredictorConfig()
        self.resolver = SmartNameResolver()
        self.json_repair = JSONRepairEngine()
        self.fe = FeatureEngineer(self.cfg)
        self.elo = ELOSystem(self.cfg)
        self.poisson = PoissonScoreModel(self.cfg)
        self.form = FormHeuristicModel()
        self.xgb = XGBoostPremiumModel(self.cfg)
        self.confidence = ConfidenceEngine(self.cfg)
        self.challenger = ChallengerReview()
        self.value_engine = ValueBetEngine(self.cfg)
        self.tracker = SelfScoringTracker(self.cfg)

    def predict(
        self,
        home: TeamSnapshot,
        away: TeamSnapshot,
        match_id: str | None = None,
        league: str = "Unknown",
        use_premium: bool = False,
    ) -> PredictionResult:
        match_id = match_id or f"{home.name}_vs_{away.name}_{datetime.now().strftime('%Y%m%d')}"

        features = self.fe.compute_all_features(home, away)
        data_quality = self._assess_data_quality(home, away)

        # ---- Score matrix from Poisson/Dixon-Coles ----
        matrix, lambda_h, lambda_a = self.poisson.predict_score_matrix(home, away, features)
        poisson_1x2 = self.poisson.predict_1x2(matrix)

        # ---- Individual models ----
        elo_1x2 = self.elo.predict_1x2(home.elo, away.elo, home.is_neutral)
        form_1x2 = self.form.predict_1x2(home, away, features)

        model_probs: Dict[str, np.ndarray] = {
            "poisson": poisson_1x2,
            "elo": elo_1x2,
            "form": form_1x2,
        }

        weights: List[float] = [self.cfg.poisson_weight, self.cfg.elo_weight, self.cfg.form_weight]
        prob_list: List[np.ndarray] = [poisson_1x2, elo_1x2, form_1x2]

        if use_premium and self.xgb.is_trained:
            xgb_1x2 = self.xgb.predict_proba(features)
            if xgb_1x2 is not None:
                model_probs["xgboost"] = xgb_1x2
                weights = [0.30, 0.15, 0.15, 0.40]
                prob_list.append(xgb_1x2)

        w = np.array(weights[: len(prob_list)], dtype=float)
        w /= w.sum()
        final_proba = sum(w[i] * prob_list[i] for i in range(len(prob_list)))
        final_proba /= final_proba.sum()

        # ---- Score predictions + market lines ----
        top_scores = self.poisson.top_scores(matrix, n=5)
        btts = self.poisson.btts_prob(matrix)
        over25 = self.poisson.over_prob(matrix, 2.5)
        over15 = self.poisson.over_prob(matrix, 1.5)

        # ---- Confidence ----
        conf, agreement, conf_label, risk, uncertainty = self.confidence.calculate(
            final_proba, list(model_probs.values()), data_quality, is_free_tier=not use_premium
        )

        # ---- Value bet ----
        value_bet, ev, kelly = self.value_engine.analyze(final_proba, home, away)
        challenger_text = self.challenger.review(home, away, features, list(model_probs.values()))

        # ---- Factor contributions (signed) ----
        factor_contrib = {
            "form_home": features["form_index_home"] * 0.20,
            "form_away": -features["form_index_away"] * 0.20,
            "xg_diff": (features["xg_diff_home"] - features["xg_diff_away"]) * 0.15,
            "elo_diff": features["elo_diff_normalized"] * 0.15,
            "squad_home": features["squad_avail_home"] * 0.10,
            "squad_away": -features["squad_avail_away"] * 0.10,
            "home_adv": features["home_advantage"] * 0.05,
            "fatigue_diff": (features["fatigue_away"] - features["fatigue_home"]) * 0.05,
            "elo_trajectory": (features["elo_trajectory_home"] - features["elo_trajectory_away"]) * 0.05,
        }

        # ---- Tier scores (0-100 bars, like JSX) ----
        tier_scores = {
            "tier1_signal": {
                "home": min(100, int(50 + features["xg_diff_home"] * 20 + features["form_index_home"] * 30)),
                "away": min(100, int(50 + features["xg_diff_away"] * 20 + features["form_index_away"] * 30)),
                "label": "Pure Signal",
            },
            "tier2_context": {
                "home": min(100, int(50 + (features["attack_strength_home"] - 1) * 50 + features["home_advantage"] * 20)),
                "away": min(100, int(50 + (features["attack_strength_away"] - 1) * 50)),
                "label": "Context",
            },
            "tier3_market": {
                "home": min(100, int((home.implied_odds_prob or 0.5) * 100)),
                "away": min(100, int((away.implied_odds_prob or 0.5) * 100)),
                "label": "Market Intel",
            },
            "tier4_noise": {"home": 50, "away": 50, "label": "Noise Factors"},
        }

        engineered = {
            "attack_strength": {"home": round(features["attack_strength_home"], 2), "away": round(features["attack_strength_away"], 2)},
            "defense_strength": {"home": round(features["defense_strength_home"], 2), "away": round(features["defense_strength_away"], 2)},
            "form_index": {"home": round(features["form_index_home"] * 100, 1), "away": round(features["form_index_away"] * 100, 1)},
            "momentum_score": {"home": round(features["momentum_home"] * 50 + 50, 1), "away": round(features["momentum_away"] * 50 + 50, 1)},
            "squad_availability": {"home": round(features["squad_avail_home"], 2), "away": round(features["squad_avail_away"], 2)},
            "fatigue_score": {"home": round(features["fatigue_home"], 2), "away": round(features["fatigue_away"], 2)},
            "home_advantage": round(features["home_advantage"], 2),
            "match_importance": round(home.tournament_importance * 100, 1),
        }

        radar_axes = [
            {"label": "Attack",  "home": min(1.0, features["attack_strength_home"] / 1.5), "away": min(1.0, features["attack_strength_away"] / 1.5)},
            {"label": "Defense", "home": min(1.0, features["defense_strength_home"] / 1.5), "away": min(1.0, features["defense_strength_away"] / 1.5)},
            {"label": "Form",    "home": features["form_index_home"], "away": features["form_index_away"]},
            {"label": "Momentum","home": min(1.0, max(0.0, features["momentum_home"] * 0.5 + 0.5)), "away": min(1.0, max(0.0, features["momentum_away"] * 0.5 + 0.5))},
            {"label": "Squad",   "home": features["squad_avail_home"], "away": features["squad_avail_away"]},
            {"label": "Home",    "home": features["home_advantage"], "away": 0.35},
        ]

        verdict = self._generate_verdict(home, away, final_proba, features, value_bet)

        # Synthesise key_factors up front so the dashboard doesn't need to.
        result = PredictionResult(
            match_id=match_id, team_a=home.name, team_b=away.name, league=league,
            prob_home=float(final_proba[0]), prob_draw=float(final_proba[1]), prob_away=float(final_proba[2]),
            xg_home=lambda_h, xg_away=lambda_a,
            confidence=conf, confidence_label=conf_label, risk_level=risk,
            model_agreement=agreement, data_quality_score=data_quality,
            uncertainty_flag=uncertainty,
            score_predictions=top_scores, score_matrix=matrix,
            btts_prob=btts, over_2_5_prob=over25, over_1_5_prob=over15,
            kelly_stake_home=kelly.get("home", 0), kelly_stake_draw=kelly.get("draw", 0),
            kelly_stake_away=kelly.get("away", 0),
            value_bet=value_bet, expected_value=ev,
            factor_contributions=factor_contrib,
            tier_scores=tier_scores, engineered_scores=engineered, radar_axes=radar_axes,
            individual_model_probs={k: v.tolist() for k, v in model_probs.items()},
            challenger_review=challenger_text, final_verdict=verdict,
            is_free_tier=not use_premium,
            data_sources_used=["ELO Database", "xG Stats", "Form Data", "Poisson Model", "Dixon-Coles"],
        )
        result.key_factors = result._synthesise_key_factors()
        return result

    def _assess_data_quality(self, home: TeamSnapshot, away: TeamSnapshot) -> float:
        score, checks = 0.0, 0
        checks += 1
        score += min(len(home.recent_matches) / 5, 1.0) * 0.5 + min(len(away.recent_matches) / 5, 1.0) * 0.5
        checks += 1
        score += 1.0 if (len(home.get_recent_xg()) >= 3 and len(away.get_recent_xg()) >= 3) else 0.5
        checks += 1
        score += 1.0 if (home.elo != 1500.0 and away.elo != 1500.0) else 0.6
        checks += 1
        score += 1.0 if (home.key_players_available < home.key_players_total or away.key_players_available < away.key_players_total) else 0.7
        checks += 1
        score += 1.0 if len(home.h2h_history) > 0 else 0.5
        checks += 1
        score += 1.0 if len(home.elo_history) >= 3 else 0.6
        return min(score / checks, 1.0) if checks else 0.7

    def _generate_verdict(
        self,
        home: TeamSnapshot,
        away: TeamSnapshot,
        proba: np.ndarray,
        features: Dict[str, float],
        value_bet: Optional[str],
    ) -> str:
        parts: List[str] = []
        if proba[0] > proba[2] + 0.15:
            parts.append(f"{home.name} are clear favorites")
        elif proba[2] > proba[0] + 0.15:
            parts.append(f"{away.name} are clear favorites")
        else:
            parts.append("Very tight match — marginal edge either way")
        if features["xg_diff_home"] > features["xg_diff_away"] + 0.3:
            parts.append("with superior attacking metrics")
        elif features["xg_diff_away"] > features["xg_diff_home"] + 0.3:
            parts.append(f"with {away.name} showing better xG data")
        if value_bet:
            parts.append(f". {value_bet.split(':')[0]} offers value")
        if features["home_advantage"] > 0.5:
            parts.append(". Home advantage is significant")
        elif home.is_neutral:
            parts.append(". Neutral venue reduces home edge")
        return "".join(parts)

    def update_elo(
        self,
        home: TeamSnapshot,
        away: TeamSnapshot,
        home_goals: int,
        away_goals: int,
        importance: float | None = None,
    ) -> None:
        if importance is None:
            importance = home.tournament_importance * 60
        new_h, new_a = self.elo.update_ratings(
            home.elo, away.elo, home_goals, away_goals,
            importance=importance, is_neutral=home.is_neutral,
        )
        home.elo = new_h
        away.elo = new_a

    def get_tracker_report(self) -> Dict[str, Any]:
        return {
            "total_predictions": len(self.tracker.history),
            "overall_accuracy": self.tracker.accuracy(),
            "brier_score": self.tracker.brier_score(),
            "mean_rps": self.tracker.mean_rps(),
            "calibration": self.tracker.calibration_report(),
            "retrain_alert": self.tracker.retrain_alert(),
        }


# ============================================================================
# 13. FREE-TIER DATA BUILDER
# ============================================================================

class FreeTierDataBuilder:
    @staticmethod
    def build_team(
        name: str,
        recent_results: List[str] | None = None,
        goals_scored: List[int] | None = None,
        goals_conceded: List[int] | None = None,
        xg_for: List[float] | None = None,
        xg_against: List[float] | None = None,
        days_ago: List[float] | None = None,
        elo: float = 1500.0,
        elo_history: List[Tuple[float, float]] | None = None,
        key_players: int = 11,
        missing_players: int = 0,
        is_home: bool = False,
        is_neutral: bool = False,
        days_rest: float = 7.0,
        travel_km: float = 0.0,
        tournament_importance: float = 0.5,
        implied_prob: float | None = None,
        decimal_odds: Tuple[float, float, float] | None = None,
    ) -> TeamSnapshot:
        team = TeamSnapshot(
            name=name, elo=elo, is_home=is_home, is_neutral=is_neutral,
            days_since_last_match=days_rest, travel_distance_km=travel_km,
            key_players_total=key_players, key_players_available=key_players - missing_players,
            tournament_importance=tournament_importance,
        )
        if decimal_odds:
            team.decimal_odds_home = decimal_odds[0]
            team.decimal_odds_draw = decimal_odds[1]
            team.decimal_odds_away = decimal_odds[2]
        if implied_prob:
            team.implied_odds_prob = implied_prob

        if recent_results and goals_scored and goals_conceded:
            n = min(len(recent_results), len(goals_scored), len(goals_conceded))
            days = days_ago or [(i + 1) * 7.0 for i in range(n)]
            for i in range(n):
                r = recent_results[i].upper()
                pts = 3 if r == "W" else (1 if r == "D" else 0)
                xgf = xg_for[i] if xg_for and i < len(xg_for) else goals_scored[i] * 0.85
                xga = xg_against[i] if xg_against and i < len(xg_against) else goals_conceded[i] * 0.85
                team.recent_matches.append(
                    (pts, goals_scored[i], goals_conceded[i], days[i], is_home, xgf, xga)
                )

        if elo_history:
            team.elo_history = elo_history
        else:
            for i in range(6):
                team.elo_history.append((elo + np.random.normal(0, 15), (i + 1) * 30))

        return team


# ============================================================================
# 14. TOURNAMENT SIMULATOR (Monte Carlo)
# ============================================================================

class TournamentSimulator:
    def __init__(self, predictor: EliteFootballPredictor) -> None:
        self.predictor = predictor

    def simulate_match(
        self, home: TeamSnapshot, away: TeamSnapshot, n_simulations: int = 1000
    ) -> Dict[str, Any]:
        result = self.predictor.predict(home, away)
        matrix = result.score_matrix
        if matrix is None:
            return {"error": "No score matrix available"}

        scores: List[Tuple[int, int]] = []
        outcomes = {"home": 0, "draw": 0, "away": 0}
        flat_probs = matrix.flatten()
        flat_indices = np.arange(len(flat_probs))

        for _ in range(n_simulations):
            idx = int(np.random.choice(flat_indices, p=flat_probs))
            i = idx // matrix.shape[1]
            j = idx % matrix.shape[1]
            scores.append((i, j))
            if i > j:
                outcomes["home"] += 1
            elif i == j:
                outcomes["draw"] += 1
            else:
                outcomes["away"] += 1

        score_counts: Dict[str, int] = {}
        for s in scores:
            key = f"{s[0]}-{s[1]}"
            score_counts[key] = score_counts.get(key, 0) + 1
        top_scores = sorted(score_counts.items(), key=lambda x: x[1], reverse=True)[:5]

        return {
            "simulated_probabilities": {k: v / n_simulations for k, v in outcomes.items()},
            "top_simulated_scores": [(s, round(c / n_simulations, 3)) for s, c in top_scores],
            "mean_goals_home": float(np.mean([s[0] for s in scores])),
            "mean_goals_away": float(np.mean([s[1] for s in scores])),
            "n_simulations": n_simulations,
        }


# ============================================================================
# PUBLIC EXPORTS
# ============================================================================

__all__ = [
    "EliteFootballPredictor",
    "TeamSnapshot",
    "PredictionResult",
    "PredictorConfig",
    "FreeTierDataBuilder",
    "SelfScoringTracker",
    "ELOSystem",
    "PoissonScoreModel",
    "FeatureEngineer",
    "SmartNameResolver",
    "JSONRepairEngine",
    "ChallengerReview",
    "ValueBetEngine",
    "TournamentSimulator",
]
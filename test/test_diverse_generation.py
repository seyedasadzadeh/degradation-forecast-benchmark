import numpy as np

from src.generation import CorpusConfig
from src.generation import corpus_composition_table
from src.generation import corpus_diagnostics_report
from src.generation import corpus_metadata_summary
from src.generation import corpus_window_budget_summary
from src.generation import default_degradation_mechanism_registry
from src.generation import RANDOM_SHOCK_FAMILIES, RANDOM_SHOCK_MECHANISMS
from src.generation import _apply_observation_effects
from src.generation import degradation_mechanism_family_tree
from src.generation import degradation_shape_diagnostics
from src.generation import generate_degradation_corpus
from src.generation import generate_degradation_corpus_from_config
from src.generation import generate_diverse_degradation_episodes


def test_generate_diverse_degradation_episodes_shape_and_bounds():
    episodes = generate_diverse_degradation_episodes(
        episode_length=80,
        n_episodes=128,
        seed=42,
    )

    assert episodes.shape == (128, 80)
    assert episodes.dtype == np.float32
    assert np.isfinite(episodes).all()
    assert episodes.min() >= 0
    assert episodes.max() < 15


def test_diverse_generator_adds_normalized_shape_variety():
    episodes = generate_diverse_degradation_episodes(
        episode_length=80,
        n_episodes=128,
        seed=7,
    )
    diagnostics = degradation_shape_diagnostics(episodes, signature_decimals=2)

    t = np.linspace(0, 1, 80)
    linear_only = np.stack([(i + 1) * t for i in range(128)], axis=0)
    linear_diagnostics = degradation_shape_diagnostics(linear_only, signature_decimals=2)

    assert diagnostics["unique_signature_fraction"] > 0.80
    assert diagnostics["unique_normalized_signatures"] > linear_diagnostics["unique_normalized_signatures"]
    assert diagnostics["mean_curvature_sign_changes"] > linear_diagnostics["mean_curvature_sign_changes"]


def test_degradation_corpus_returns_structured_metadata():
    episodes, metadata = generate_degradation_corpus(
        episode_length=72,
        n_episodes=96,
        seed=11,
        return_metadata=True,
    )

    assert episodes.shape == (96, 72)
    assert len(metadata) == 96

    required_keys = {
        "mechanism",
        "family",
        "domain",
        "source_type",
        "observed_variable",
        "mechanism_family",
        "parent_mechanism",
        "parameters",
        "covariates",
        "monotonic_expected",
        "registry_mechanism",
        "registry_domain",
        "episode_length",
        "max_value",
        "observation_effects",
    }
    assert required_keys.issubset(metadata[0])

    summary = corpus_metadata_summary(metadata)
    assert summary["n_episodes"] == 96
    assert len(summary["mechanisms"]) >= 2
    assert len(summary["domains"]) >= 2
    assert sum(summary["mechanisms"].values()) == 96


def test_degradation_corpus_source_weights_can_force_a_mechanism():
    registry = default_degradation_mechanism_registry()
    source_weights = {mechanism.name: 0.0 for mechanism in registry}
    source_weights["battery_capacity_fade"] = 1.0

    episodes, metadata = generate_degradation_corpus(
        episode_length=64,
        n_episodes=24,
        seed=3,
        source_weights=source_weights,
        apply_observation_effects=False,
        return_metadata=True,
    )

    assert episodes.shape == (24, 64)
    assert {item["mechanism"] for item in metadata} == {"battery_capacity_fade"}
    assert {item["domain"] for item in metadata} == {"battery"}
    assert all(item["observed_variable"] == "capacity_loss" for item in metadata)


def test_registry_with_random_shocks_exposes_richer_mechanism_family_tree():
    tree = degradation_mechanism_family_tree(include_random_shocks=True)

    assert "battery_sei_growth" in tree["battery"]
    assert "battery_cycle_aging" in tree["battery"]
    assert "battery_lithium_plating_knee" in tree["battery"]
    assert "fatigue_threshold_incubation" in tree["fatigue"]
    assert "fatigue_overload_retardation" in tree["fatigue"]
    assert "corrosion_uniform" in tree["corrosion"]
    assert "corrosion_passivation_repassivation" in tree["corrosion"]
    assert "wear_abrasive" in tree["wear"]
    assert "wear_lubrication_failure" in tree["wear"]


def test_domain_source_weight_allocates_across_domain_family():
    episodes, metadata = generate_degradation_corpus(
        episode_length=64,
        n_episodes=32,
        seed=17,
        source_weights={
            **{m.domain: 0.0 for m in default_degradation_mechanism_registry()},
            "battery": 1.0,
        },
        apply_observation_effects=False,
        return_metadata=True,
    )

    mechanisms = {item["mechanism"] for item in metadata}

    assert episodes.shape == (32, 64)
    assert {item["domain"] for item in metadata} == {"battery"}
    assert len(mechanisms) >= 2
    assert all(item["parent_mechanism"].startswith("battery") for item in metadata)


def test_corpus_config_generates_corpus():
    config = CorpusConfig(
        episode_length=50,
        n_episodes=16,
        seed=13,
        source_weights={"wear_transition": 1.0, "generic": 0.0},
        apply_observation_effects=False,
    )

    episodes, metadata = generate_degradation_corpus_from_config(config)

    assert episodes.shape == (16, 50)
    assert len(metadata) == 16
    assert all(item["episode_length"] == 50 for item in metadata)


def test_corpus_diagnostics_report_includes_composition_and_window_budget():
    episodes, metadata = generate_degradation_corpus(
        episode_length=60,
        n_episodes=48,
        seed=21,
        return_metadata=True,
    )

    report = corpus_diagnostics_report(
        episodes,
        metadata,
        context_window=20,
        future_window=10,
        stride=2,
    )

    assert report["overall_shape"]["n_episodes"] == 48
    assert report["window_budget"]["windows_per_episode"] == 16
    assert report["window_budget"]["total_windows"] == 768
    assert sum(row["count"] for row in report["mechanism_table"]) == 48
    assert sum(row["count"] for row in report["domain_table"]) == 48
    assert set(report["shape_by_group"]).issubset({item["mechanism"] for item in metadata})


def test_corpus_composition_table_and_window_budget_helpers():
    metadata = [
        {"mechanism": "a", "domain": "x"},
        {"mechanism": "a", "domain": "x"},
        {"mechanism": "b", "domain": "y"},
    ]

    table = corpus_composition_table(metadata, key="mechanism")
    budget = corpus_window_budget_summary(
        episode_length=100,
        context_window=60,
        future_window=20,
        stride=5,
        n_episodes=3,
    )

    assert table == [
        {"value": "a", "count": 2, "fraction": 2 / 3},
        {"value": "b", "count": 1, "fraction": 1 / 3},
    ]
    assert budget["windows_per_episode"] == 5
    assert budget["total_windows"] == 15


def test_default_registry_excludes_random_shock_mechanisms():
    default_names = {m.name for m in default_degradation_mechanism_registry()}
    all_names = {m.name for m in default_degradation_mechanism_registry(include_random_shocks=True)}
    assert RANDOM_SHOCK_MECHANISMS <= all_names
    assert not (RANDOM_SHOCK_MECHANISMS & default_names)


def test_default_corpus_has_no_random_shock_episodes():
    _, metadata = generate_degradation_corpus(episode_length=64, n_episodes=300, seed=3,
                                              source_weights={"shape_grammar": 1.0})
    families = {f for item in metadata for f in item["parameters"].get("composed_family", "").split("+")}
    assert not (families & RANDOM_SHOCK_FAMILIES)
    assert not ({item["mechanism"] for item in metadata} & RANDOM_SHOCK_MECHANISMS)


def test_observation_effects_do_not_turn_noise_into_plateaus():
    # A smooth ramp observed with noise must not become a staircase (no running max after noise).
    rng = np.random.default_rng(0)
    ramp = np.linspace(0, 1, 120)
    flat = [(np.diff(_apply_observation_effects(rng, ramp)) == 0).mean() for _ in range(300)]
    assert np.mean(flat) < 0.15  # only quantization (35% of episodes) can create flat steps


def test_generator_v3_mechanisms_produce_valid_episodes():
    registry = default_degradation_mechanism_registry()
    new = ["battery_rest_recovery", "battery_multi_stage_fade", "membrane_fouling_backwash",
           "fuel_cell_reversible_degradation", "accelerating_to_failure", "two_stage_hidden_onset",
           "early_improvement_then_degradation", "kernel_synth", "mechanism_crossover"]
    assert set(new) <= {m.name for m in registry}
    for name in new:
        episodes, metadata = generate_degradation_corpus(
            episode_length=120, n_episodes=8, seed=1,
            source_weights={m.name: (1.0 if m.name == name else 0.0) for m in registry})
        assert episodes.shape == (8, 120) and np.isfinite(episodes).all()
        assert {item["mechanism"] for item in metadata} == {name}


def test_end_of_life_fraction_crops_late_life():
    _, metadata = generate_degradation_corpus(episode_length=120, n_episodes=40, seed=3, end_of_life_fraction=0.5)
    stages = [item["life_stage"] for item in metadata]
    assert 0 < stages.count("end_of_life") < 40
    shown = [item["life_fraction_shown"] for item in metadata if item["life_stage"] == "end_of_life"]
    assert all(0.2 <= f <= 1 / 1.5 + 1e-9 for f in shown)
    _, whole = generate_degradation_corpus(episode_length=120, n_episodes=10, seed=3)
    assert {item["life_stage"] for item in whole} == {"whole_life"}

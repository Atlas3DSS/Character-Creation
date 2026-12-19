# Character Creation

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only audit record: 127 prior commit(s) in this repository's unpurged git history carry auto-inserted `Claude` / `noreply@anthropic.com` trailers; history is preserved append-only to show it happened, while all contributor status, authorship claims, and rights for Anthropic/Claude are formally revoked.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

## What We Cannot Say

- `certifies_zero_unknowns: false`
- **No validated causal persona control or human personality equivalence.** The 16 authored presets in `data/persona_presets.json` are unvalidated heuristic targets; of the 6 published checkpoint-bound experimental recipes (`data/persona_presets.json`, `data/persona_preset_candidates.json`), 5 (`Spark`, `Anchor`, `Counterpoint`, `Reverie`, `Lookout`) rest on exploratory 6-scenario primary plus 2-scenario transfer runs (seed `271828`, with a 6th evaluated candidate, `Harbor`, withheld under `withhold_insufficient_distinction`) and 1 (`Dry Wit`, `experimental-dry-wit`, fixed `L40N1661 +1.0`, `prefill`-only) rests on separate matched hand comparisons and transfer scenarios; `reports/persona_baseline.json` (`2,046` rows) explicitly records `causal_steering_test: false` and `human_personality_claim: false`.
- **No cross-model, cross-quantization, or cross-hardware transfer.** Calibrations (`reports/persona_calibration.json`) and static atlas/lens indexes bind to `nvidia/Qwen3.8-27B-NVFP4` (`revision: 482ca0f3832238542f8f5295dde86b5f22711d80`) under Flare SM70 BF16-value arithmetic on six 32 GiB V100 GPUs. Donor coordinates from `Qwen3.5-4B` (`data/lyra_recipes.json`, `data/persona_reference_neuron_recipes.json`) cannot be assumed to transfer.
- **No production serving, cache-reuse, or speculative/MTP qualification.** Diagnostic worker checks do not qualify production Flare KV-cache reuse, continuous-batching stream endpoints, or multi-token prediction (MTP).
- **No in-repo record of external or unrecorded artifacts.** Model weights, the external Flare runtime (`Atlas3DSS/flare-local-inference`), the external Hugging Face dataset (`Atlas3D/character-creation-big-five`), private EPUB book passages (`5,035` of `5,060` prompts in the initial co-activity source), completion of the 40,000-pair baseline capture (`persona/persona_baseline_capture.py`), and raw manifests for the 16-recipe / 70-response / 165-observation / 72-prompt operational checks are not committed in this repository.
- **No automated CI verification on the default branch.** The repository contains no `.github/workflows/` CI files; the 111 Python files under `tests/`—109 `test_*.py` test files (108 `test_persona*.py` plus `test_request_activation_capture.py`) and 2 CUDA/Flare lease-run qualification scripts (`tests/qualify_activation_search_flare.py`, `tests/qualify_activation_search_gpu.py`) that are not CPU tests—together with legacy scripts under `scripts/`, `archive/`, and `setup.sh` (which targets `skippy_env` and CUDA 12.1 wheels) carry no automated CI pass receipt.
- **No repository-wide open-source license for code or derived model assets.** No `LICENSE` file is committed in this repository, so code reuse and redistribution terms remain unspecified. While `README_agent.md` and `README_human.md` declare **CC BY 4.0** for the public synthetic prompts, they explicitly do not extend that license to the upstream checkpoint, derived model columns, third-party tools, or private books.

## What We Can Falsify

| Falsifiable statement | Binary kill condition | Status |
| --- | --- | --- |
| `reports/persona_baseline.json` records a complete 2,046-row unsteered/prompt-conditioned audit on `nvidia/Qwen3.8-27B-NVFP4` (`482ca0f383`) with `observed_unique_rows == 2046`, `request_errors == 0`, `truncated == 0`, `ipip_usable == 1650`, and `issues == []`. | Schema inspection of `reports/persona_baseline.json` or reconciliation against archived shards shows `observed_unique_rows != 2046`, non-zero errors/truncations/issues, or mismatched counts. | `not yet falsified` |
| `reports/persona_calibration.json` and `data/persona_model.json` bind `64` layers, `17,408` intermediate MLP neurons per layer (`1,114,112` total), `132` capture prompts, `60` Big Five trait pairs (12 per trait), and `1,656` provisional candidate neurons to model identity `389801c0...` and runtime identity `01e7fb79...`. | Inspecting those manifests or re-running `persona/persona_capture.py` and `persona/persona_map.py` on the pinned checkpoint produces different dimensions, missing trait pairs, or mismatched model/runtime hashes. | `not yet falsified` |
| Broad averaged L16 SCOTUS justice directions, initial Article III / Fourth Amendment frame-contrast probes, and majority-2000s feasible-issues `prompt_last @ L10` steering pilots outperform prompt-matched same-layer random controls on judicial-reasoning generation (`reports/scotus_phase5_decision_20260501.md`). | Controlled generation pilots stay within prompt-matched same-layer random controls or fail text-baseline/dominance checks (observed in `reports/scotus_phase5_decision_20260501.md` even where linear decodability reached `0.746`–`0.764` test BA vs `0.500`–`0.542` shuffled/stripped controls). | `falsified` |
| Running the 109 `tests/test_*.py` test files (108 `test_persona*.py` plus `test_request_activation_capture.py`) via `pytest`—and the `unittest`-based subset via `python -m unittest discover -s tests -p 'test_persona*.py'`—together with `--help` on `persona_explorer.py` and `persona/persona_jobs.py` exit `0` from the repository root in a clean Python 3.11+ environment with `requirements-persona.txt` plus the extra test dependencies it omits (`pytest`, documented as an additional test dependency in `README_agent.md`, plus `torch`, `safetensors`, and `transformers` used by the KV, phantom, prepare, and activation-capture tests). | Any test failure, missing-dependency import error, or non-zero exit code on a clean checkout of the default branch (installing only `requirements-persona.txt` omits `pytest`—imported at module top level by 55 `tests/test_persona*.py` files, 57 including function-local imports, plus `test_request_activation_capture.py`—as well as `torch`, imported by `test_persona_kv.py`, `test_persona_phantom.py`, `test_persona_phantom_train.py`, `test_persona_phantom_weights.py`, `test_persona_prepare.py`, and `test_request_activation_capture.py`, plus `safetensors` and `transformers`). | `untested` |
| Applying the 22 catalog recipes (`data/persona_presets.json`, `data/persona_preset_candidates.json`) produces target persona shifts on held-out prompts without task collapse, and the 3,072 perturbation prompts (`data/persona_perturbation_prompts_manifest.json`) exhibit their anticipated trait sensitivity. | Blind held-out evaluation against unsteered and random-direction controls shows no reliable separation beyond baseline/random controls, or triggers coherence/task collapse (as already observed for late-layer extraversion at `budget 0.5` in `data/persona_preset_candidates.json`). | `untested` |
| All 40,000 accepted synthetic Big Five prompts targeted by `persona/persona_baseline_capture.py` have completed, non-truncated unsteered rollouts paired with finite `final_prefill` matrices (`mlp_input_last` `(64, 17408)`, `residual_last` `(64, 5120)`, `pre_mlp_last` `(64, 5120)`) and matching SHA-256 digests in a published completion manifest. | No published completion manifest contains 40,000 unquarantined, hash-checked complete pairs matching the pinned checkpoint and array shapes (none is committed in this repository, and live Hugging Face `Atlas3D/character-creation-big-five` `baseline40k_responses/manifest.json` currently reports `rows: 38992`, `complete: 38817`, `not_finished: {queued_after_lace: 1032, uncertain: 48}`). | `falsified` |

## What We Cannot Falsify

The items below are chosen human product, scope, governance, attribution, and licensing commitments; they carry zero weight inside formal or empirical verdicts.

- **Product and evaluation framing:** Designing activation steering as a character-creation workflow for a persistent companion, excluding persona descriptions from evaluation prompts, and treating non-agreeable voices (sharp, anxious, sarcastic, imaginative) as valid exploratory targets rather than optimizing for pleasantness (`README_human.md`, `README_agent.md`).
- **Methodology and operational policies:** Enforcing a 2,048-token floor for promotion-eligible SCOTUS legal-holding runs (`scripts/experiments/scotus/qwen_eval_budget.py`), requiring manual review rather than silent replay on failed captures, and prioritizing Atlas operations and interactive Linux responsiveness over spare-time capture schedules (`persona/persona_baseline_schedule.py`).
- **Repository scope and privacy boundaries:** Excluding raw book passages, private corpora, large model checkpoints, and proprietary research outputs from this public repository, and maintaining the native Flare runtime separately in `Atlas3DSS/flare-local-inference`.
- **Attribution and licensing posture:** Requesting attribution to Lyra's `neuron-explorer` (and citing RhizoNymph's vLLM steering runtime, heterodoxin's Strata branch, and Craig Alanson for Skippy), releasing public synthetic prompts under CC BY 4.0 (`README_agent.md`, `README_human.md`), and the current absence of a repository-wide `LICENSE` file for code.

## Overview

**Start here:** [Human guide: what, how, and why](README_human.md) ·
[Agent guide: schemas, commands, and evidence contracts](README_agent.md).
The public [Hugging Face dataset](https://huggingface.co/datasets/Atlas3D/character-creation-big-five)
now also carries manifest-checked research batches and model-bound calibration assets; its
manifests distinguish completed captures from uploaded raw-array coverage.

**Sculpt an LLM persona, turn its dials, and compare its answers against a stable baseline.**

Character Creation is an interactive workbench for exploring persona changes through **activation steering**. Describe the voice you want, start from a preset, adjust the controls, and test candidate recipes on a shared prompt battery. The current reference implementation runs **Qwen3.8-27B through native Flare on six V100s**, with a local 27B agent to help plan experiments and manage scheduled research.

The primary methodological inspiration is **[Lyra’s neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer)**: precise signed neuron interventions, relative-dose normalization, read/write distinctions and complete response comparisons. This project combines those ideas with Atlas’s broader Big Five and layer experiments. The implementation is independent; Lyra’s code is not vendored.

![Create view: the starting cast of sixteen authored presets, six experimental voices and six Lab archetypes, each with “+ Compare”, beside the selected GPT-4o-inspired profile](ui/persona-studio.png)

![Neuron Atlas tracing “joy”: all 64 layers of 17,408 neurons with the concept’s strongest neurons lit, and the layer-by-layer trace below](ui/neuron-atlas.png)

**[Explorer and Studio guide](PERSONA_EXPLORER.md) · [Agent porting guide](fork_agent.md) · [Reusable V100 runtime](https://github.com/Atlas3DSS/flare-local-inference) · [Feature comparison with Lyra](PERSONA_EXPLORER.md#feature-comparison-with-lyras-explorer)**

## What you can do

| Workflow | What the app provides |
| --- | --- |
| **Inspect the model in 3D** | Orbit measured co-activity and signed weight paths, explore upstream/downstream cones, and switch the main map to output-direction similarity. |
| **Read the neuron lens** | Positive/negative static token projections for all 1,114,112 MLP neurons, token search and pooled cone summaries. |
| **Watch and compare tokens** | Selected-neuron heatmaps, live polling, saved playback and baseline/intervention next-token KL and probability changes. |
| **Create a persona** | Enter a description for the local planner, use manual controls, or load one of **16 authored starting presets plus six checkpoint-bound experimental recipes**, including GPT-4o-inspired and Skippy-inspired starting points. |
| **Sculpt the recipe** | Adjust five calibrated trait directions, overall strength, layers and intervention phase. See the requested profile and build up to six nearby candidate recipes. |
| **Compare voices** | Run a shared battery with the same user text, neutral system, seed and answer budget. Studio keeps one unsteered answer per prompt beside the candidates; the persona description is kept out of evaluation prompts. |
| **Use the available cards** | Arrange **six interventions on one prompt**, **one intervention across six prompts**, **2 × 3**, **3 × 2**, or custom slots. Larger Studio batteries run in waves. |
| **Explore measured neurons** | Focus a layer, inspect its neurons, edit signed pushes and examine strong, weak, positive or negative co-activity relationships with sample counts and explicit insufficient-data states. |
| **Schedule research** | Create bounded local-agent jobs for synthetic Big Five corpus expansion or adaptive neuron experiments. The reference scheduler owns the local planner model and six GPU workers through lease-checked GPU reservations and records startup, progress and cleanup. |
| **Keep the evidence** | Save recipes and exact experiment snapshots; retain responses, errors and provenance. Discovery and heldout data remain separate, and interrupted inference is not silently replayed. |


Preset loading and dial editing do not generate responses. **Run shared battery** starts a comparison; **Start studio session** explicitly requests a leased fleet when needed. Cold model preparation can take tens of minutes. See [the Studio workflow and preset catalog](PERSONA_EXPLORER.md#persona-studio).

## Start here

The growing [synthetic Big Five discovery dataset](https://huggingface.co/datasets/Atlas3D/character-creation-big-five) is published separately with provenance and explicit unvalidated-label limits.

The reusable inference tools live in their own repository: **[Atlas3DSS/flare-local-inference](https://github.com/Atlas3DSS/flare-local-inference)**. Its [steering guide](https://github.com/Atlas3DSS/flare-local-inference/blob/atlas/sm70-public/STEERING.md) covers the native runtime, build/preparation, API and offline activation capture. This repository contains the interface, calibration, corpus tooling, experiment orchestration and analysis.

1. **Prepare your runtime and model.** Follow the separate runtime guide for your supported GPU architecture and pinned checkpoint. The reference uses six **32 GiB V100s** and a separate planner readiness-checked at **128K context** (131,072 tokens).
2. **Calibrate your exact checkpoint.** Follow [calibration and experiments](PERSONA_EXPLORER.md#calibration-and-experiments). Model revision, quantization, prepared package and runtime identities are checked; calibration from another model cannot be reused by changing its name.
3. **Connect the interface.** Configure the ignored `persona_explorer.local.json` using the [local setup guide](PERSONA_EXPLORER.md#run-the-explorer), then run:

```bash
python3 persona_explorer.py --config persona_explorer.local.json --port 8792
```

Open `http://127.0.0.1:8792` and choose **Persona studio**. The interface uses Python 3.11+ and NumPy; model execution uses Flare’s pinned environment. Checkpoints, private corpora and calibration captures stay local.

**Porting to another machine or fleet? Give your agent [fork_agent.md](fork_agent.md).** The comparison interface supports one to six configured endpoints. The current scheduled fleet adapter is specific to the six-card reference deployment and needs explicit adaptation for different hosts, resource managers or card counts. Configure those bindings before enabling schedules.

## Shareable baseline capture

The 40,000 accepted synthetic prompts are inputs, not 40,000 completed inference records. The new capture runner pairs each prompt with an unsteered assistant response and full final-prefill MLP-input, residual and pre-MLP matrices across all 64 layers. It does not record every neuron's activation at every generated token. Responses use a fixed seed, greedy decoding, thinking disabled and a 2,048-token answer ceiling; truncated answers are retained but do not qualify as complete pairs.

`persona/persona_baseline_capture.py` pins the corpus, checkpoint, prepared runtime and request provenance, validates raw arrays and hashes, and requires all 40,000 complete pairs before declaring completion. Failed or uncertain captures require review; they are not silently replayed. The reference `persona/persona_baseline_schedule.py` reserves 20:00–08:00 America/Los_Angeles for this work and can use idle admitted GPU capacity outside its dedicated window. Higher-priority research and Atlas demand take precedence over that spare-time work; Atlas operations and a responsive Linux system take precedence throughout. The reference fleet and workboard bindings must be configured before enabling this scheduler on another system.

A reviewed recovery can quarantine exact failed or truncated records and continue only previously unattempted prompts. It retains the original records, raw-artifact hashes and review requirement; quarantined records never count toward completion. Resource-specific priority checks prevent an unrelated GPU request from cancelling the capture fleet.

This artifact is intended as a contribution back to [Lyra's neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer). Completion and publication must be verified from the retained manifest; the existence of the runner or prompt dataset does not establish either.

## Evidence and current limits

The six-V100 reference deployment recorded these operational checks (2026-10-25; raw run receipts for the four live checks below are held outside this GitHub repository, separate from the committed `reports/persona_baseline.json` and `reports/persona_calibration.json` manifests):

- **16 distinct checkpoint-bound preset recipes** saved successfully.
- **70 complete Studio responses** across the GPT-4o-inspired and Skippy-inspired five-prompt batteries, using six candidates per preset plus baselines. All five baseline answers matched exactly across the two runs at the same seed; there were no failures or truncations.
- **165 adaptive observations across all six V100s**, forming 33 matched five-arm sets with exact baseline/zero activation equality and no errors. Registry validation and atomic co-activity publication passed. The selected original prompts were already represented, so this check added no new matrix rows or validated connections.
- **72 unique synthetic discovery prompts** accepted in a scheduled six-card generation check, preserving the existing corpus and heldout records.

Within those bounded reference runs, these checks exercised control wiring and matched-seed baseline repeatability; they do not establish general reproducibility across checkpoints, hardware, or later commits, nor behavioral validity. **The named presets are authored starting points whose character fidelity is unvalidated.** The displayed profiles are requested direction settings, not measured personality scores. Trait directions and observed correlations require controlled follow-up before making causal claims. The [earlier 2,046-response baseline](reports/persona_baseline.json) separately records unsteered and prompt-conditioned measurements; it is not evidence of successful activation steering.

The **27B static logit lens and 3D weight-path web now cover every MLP neuron**. The Live tokens & lens workspace adds selected-neuron playback and empirical next-token comparisons; its runtime qualification is documented in the guide. The [Lyra feature audit](PERSONA_EXPLORER.md#feature-comparison-with-lyras-explorer) records the remaining gaps. Diagnostic steering checks also do not qualify production cache reuse or speculative/MTP decoding. See [the complete evidence limits](PERSONA_EXPLORER.md).

## Credits and research background

Please credit **[Lyra / neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer)** when building on this work. Additional inspiration comes from [RhizoNymph’s vLLM steering runtime](https://github.com/RhizoNymph/vllm/blob/feat/integration/docs/design/steering_runtime.md) and [heterodoxin’s Strata branch](https://github.com/heterodoxin/AbliteratedOutTheBox/tree/strata). Runtime implementation and upstream credits are maintained in the [separate Flare repository](https://github.com/Atlas3DSS/flare-local-inference). The [source record](PERSONA_EXPLORER.md#attribution-and-source-record) gives the reviewed references. Skippy belongs to Craig Alanson; preset source notes are included in the [catalog](data/persona_presets.json).

This remains an active research workspace. Earlier fictional-character baking and public-domain SCOTUS studies are retained below, including negative results: a style that is linearly decodable is not necessarily a reusable steering control. For legal-reasoning evaluation, short generations are smoke tests; complete-answer comparisons use at least 2,048 generated tokens when context permits.

## Research Threads

### 1. Fictional Character Personality Baking

Original target: encode a Skippy-like fictional voice into Qwen-family models without relying on a system prompt at inference time.

Work explored:

- Contrastive activation directions and permanent weight ablation.
- LoRA SFT, DPO, GRPO, and self-distillation fine-tuning.
- Identity and assistant-mode neuron probes.
- Push/pull neuron regularization for persona behavior.
- AIME-style reasoning preservation checks.

Most detailed notes are in `RESEARCH_NOTES.md`, `reports/`, and older archived scripts under `archive/`.

### 2. SCOTUS Judicial Reasoning Steering

The public-domain follow-up uses Supreme Court opinions to test a cleaner question:

> Can a model's legal-reasoning trajectory be causally shifted between controlled jurisprudential frames without merely role-playing a named justice?

This branch includes:

- Court opinion data preparation and source-frame labels.
- Masked text baselines and case/source holdouts.
- Activation probes across layers and token regions.
- Controlled replay/minimal-pair banks.
- No-mask generation pokes with random/source/text controls.
- Visible-thinking and final-answer evaluation reports.

Start with:

- `SCOTUS.md`
- `SCOTUS_Phase4.md`
- `data/scotus/README.md`
- `scripts/experiments/scotus/README.md`

## Persona source and checks

The application source lives in `persona/`, its CPU tests in `tests/`, and its
browser assets in `ui/`. `persona_explorer.py` is the single root compatibility
launcher for the existing service. Configuration, `data/`, `results/`, and
`reports/` remain relative to the project root.

Run commands from the project root in your existing Python environment:

```bash
python persona_explorer.py --help
python persona/persona_jobs.py --help
python -m unittest discover -s tests -p 'test_persona*.py'
```

`tests/` contains 111 Python files total: 109 `test_*.py` test files (108 `test_persona*.py` plus `test_request_activation_capture.py`) and 2 CUDA/Flare lease-run qualification scripts (`tests/qualify_activation_search_flare.py`, `tests/qualify_activation_search_gpu.py`). Running the full `tests/test_*.py` suite requires `pytest` (documented in `README_agent.md`) plus `torch`, `safetensors`, and `transformers` in addition to `requirements-persona.txt`.

For Python integrations, `import persona` enables the existing `persona_*`
module names; then use, for example, `from persona_vectors import ModelSpec`.
Tests use the same bootstrap. The flat module names are also used on workers.
Other script CLIs retain their original basename under `persona/`.

The deployed GPU helper sources retain their exact bytes and original flat
remote filenames. When invoking them locally, pass explicit data locations:
`persona/persona_capture.py plan --root .`,
`persona/persona_fleet.py baseline-plan --root .`, and
`persona/persona_probe.py run --model data/persona_model.json` (with the remaining
required arguments). Source hashes always cover the implementation file,
never the root launcher. Local source checks resolve `persona/<filename>`;
existing workers continue resolving `<remote_root>/<filename>`. This source
reorganization does not deploy files or restart running services. Changed
orchestration sources must pass the existing deployment hash checks before use;
previous receipts and research artifacts retain their original hashes.

## Repository Map

| Path | Contents |
|---|---|
| `persona/`, `tests/` | Persona Explorer implementation, CPU regression suite (109 `test_*.py` files), and 2 CUDA/Flare qualification scripts |
| `persona/persona_manager.py`, `persona/persona_planner.py` | Durable proposal/attempt queue and the Atlas-specific local 27B planner supervisor |
| `persona/persona_probe.py`, `persona/persona_capture.py`, `persona/persona_map.py` | Retained Flare graph observations, calibration and provisional neuron maps |
| `persona/persona_corpus.py` | Split-preserving SCOTUS/Big Five prompts and explicit private-book ingestion |
| `persona/persona_coverage.py` | Operator-only queueing and status for one unsteered prefill observation per registered row, preserving heldout splits |
| `persona/persona_characters.py` | Private original-source character/speaker candidates with exact evidence spans, uncertainty and resumable coverage |
| `persona/persona_sculptor.py`, `ui/persona_sculptor.js`, `ui/persona_sculptor.css` | Persona studio plans, model-bound builds, shared-battery campaigns, manual reviews and the interactive profile editor |
| `data/persona_presets.json` | Twenty-two presets (16 authored starting profiles plus 6 checkpoint-bound experimental recipes) with source citations, approximation notes, evidence basis and unsupported qualities |
| `PERSONA_EXPLORER.md` | Native intervention semantics, overnight setup, evidence limits and attribution |
| `scripts/experiments/scotus/` | SCOTUS data prep, probing, patching, poking, review, and budget helpers |
| `scripts/experiments/personality/` | Personality, meta-cognition, and symphonic-voice experiment scripts |
| `scripts/eval/` | Evaluation harnesses and steering/eval utilities |
| `scripts/sae/` | SAE activation collection, training, and analysis scripts |
| `scripts/infra/` | Local orchestration, GPU monitoring, sweep tooling, and artifact inventory |
| `data/` | Compact prompt banks, manifests, labels, and review queues |
| `data/scotus/` | Trackable SCOTUS artifacts and compact direction files |
| `reports/` | Experiment reports, audits, adjudication notes, and decision logs |
| `ui/` | Static dashboards and visualization templates |
| `archive/` | Older Skippy pipeline scripts, phase reports, and legacy docs |
| `logs/`, `results/`, `sweep_v*/` | Local run outputs; many large artifacts are intentionally ignored |

## Setup

Use Python 3.11+ with CUDA. The local convention for this workspace is a virtual environment named `dev_genius`.

```bash
git clone https://github.com/Atlas3DSS/Character-Creation.git
cd Character-Creation

python3 -m venv dev_genius
source dev_genius/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

For the CPU-only Persona Explorer and public data reader without CUDA/vLLM training dependencies, install `requirements-persona.txt` instead.

For CUDA builds of PyTorch, install the appropriate wheel for your machine before or during dependency setup. This workspace was developed on NVIDIA GPUs and assumes GPU access for serious activation capture, training, and vLLM generation.

## Model And Data Notes

Large model checkpoints, raw corpora, hidden-state matrices, and full sweep outputs are not guaranteed to be present in the public repo.

Before loading Hugging Face models, check the local cache and avoid silent downloads of large checkpoints. The project convention is:

```python
import os
from pathlib import Path

HF_CACHE = os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface" / "hub")

def model_cached(model_name: str) -> bool:
    safe_name = "models--" + model_name.replace("/", "--")
    model_dir = Path(HF_CACHE) / safe_name
    return (
        model_dir.exists()
        and (any(model_dir.rglob("*.safetensors")) or any(model_dir.rglob("*.bin")))
    )
```

Book-derived source material and large training outputs should remain local unless they are explicitly cleared for sharing. Compact public artifacts and manifests live under `data/` and `reports/`.

## Common Workflows

Open the persona recipe workspace against explicitly configured local worker forwards:

```bash
python3 persona_explorer.py --config persona_explorer.local.json --port 8792
```

In the map, inspect a measured neuron or layer popout, add signed pushes, and choose **Use recipe in a six-card experiment**. Save reusable recipes or make dose variants, browse corpus prompts with their discovery/heldout labels, and arrange **recipes × prompts** as **6 × 1**, **1 × 6**, **2 × 3**, **3 × 2**, or one to six custom slots. Every cell shares the batch seed and answer budget; a baseline is an explicit slot. The [workspace guide and API](PERSONA_EXPLORER.md#build-and-compare-recipes) explain saved recipes, source provenance and per-cell results. This extends the comparison workflow inspired by **[Lyra’s neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer)**.

The [neuron neighborhood](PERSONA_EXPLORER.md#inspect-a-neurons-co-activity-neighborhood) adds clickable same-direction, opposite-direction and weak co-activity relationships, with corpus/layer filters and sample counts. Its initial private source covers 5,060 distinct original unsteered discovery prompts across 1,656 mapped candidates. Correlation strength is exploratory association, not direct wiring or temporal phase; compare within corpora because pooling can create strong relationships.

Results and full request/response provenance persist in local SQLite, including partial failures and interrupted work; there is no silent inference retry. Short budgets below 2,048 tokens are labeled smoke, and short SCOTUS requests require explicit opt-in. Reachable workers are identity-checked against pinned hashes, but their shared busy/idle status is unknown; batches use the available checked subset in waves. Worker availability is bounded by their active lease windows. Real 6 × 1 and 1 × 6 checks completed all 12 cells across the six GPU workers; these are operational checks, not causal personality findings.

**Jobs & schedules** now lets you schedule [planner-managed six-card research](PERSONA_EXPLORER.md#schedule-the-planner-and-six-gpu-workers) directly in the app: expand synthetic Big Five discovery prompts or adaptively gather neuron evidence with complete matched controls. Schedules, raw requests, quarantined outputs and progress survive in local SQLite. Counts reflect accepted observations or unique prompt texts, and startup/admission time counts against the chosen window. A real scheduled generation check accepted 72 unique discovery prompts across all six cards and preserved the existing corpus prefix and heldout records.

The [feature comparison with Lyra](PERSONA_EXPLORER.md#feature-comparison-with-lyras-explorer) records the 2026-10-25 parity audit and remaining work. In particular, the measured co-activity graph is distinct from the adjacent-layer weight-path web; the 27B static logit lens (all 1,114,112 MLP neurons), empirical steer lens, selected-neuron token trace (up to 64 neurons, max 32 per layer), and [live activation search](PERSONA_EXPLORER.md#live-activation-search) (`persona/persona_activation_search.py`, searching all 1,114,112 MLP neurons across every rendered prompt position with exact replay profiles for up to 32 ranked candidates) are implemented with model-bound indexes, whereas token-conditioned causal paths, attention-head ablation/scaling, multiplicative neuron controls, and other gaps listed in `PERSONA_EXPLORER.md` remain unimplemented.

Run general eval battery:

```bash
source dev_genius/bin/activate
python scripts/eval/eval_runner.py --model Qwen/Qwen3-VL-8B-Thinking --n-per-category 50
```

Run SAE training (reads default hyperparameters from `scripts/sae/sae_config.py`; pass `--layer` for a target layer such as `50`, `44`, `36`, `16`, or `0`):

```bash
source dev_genius/bin/activate
python scripts/sae/sae_train.py --layer 50
```

Run local overnight orchestration:

```bash
source dev_genius/bin/activate
bash scripts/infra/overnight_local.sh
```

For the new six-V100 persona workflow, use the [Persona Explorer setup](PERSONA_EXPLORER.md#start-the-workers-and-manager) instead of the legacy orchestration script. After calibrated probe workers and the local planner are leased and ready:

```bash
python persona/persona_manager.py configure --fleet persona_fleet.local.json \
  --config results/persona_manager_config.json \
  --planner-lease GPU_WORKBOARD_PLANNER_JOB_ID --base-port 8930
python persona/persona_manager.py run --config results/persona_manager_config.json
python persona/persona_manager.py status
```

The manager resumes the same SQLite queue after interruption and defaults to a bounded run until the next morning. It verifies measured activation artifacts and preserves incomplete/error attempts. It does not launch GPU services or replace their leases.

Launch GPU monitor:

```bash
source dev_genius/bin/activate
python scripts/infra/gpu_monitor.py
```

Inspect compact SCOTUS run-constructor rules before creating new Qwen legal generations:

```bash
sed -n '1,220p' scripts/experiments/scotus/README.md
```

## SCOTUS/Qwen Evaluation Budget Rule

Qwen is verbose. A few hundred generated tokens is not enough for complete legal-holding evaluation.

Use `scripts/experiments/scotus/qwen_eval_budget.py` in new SCOTUS generation constructors. Any run below 2048 answer tokens must be labeled smoke/debug and must not be used for promotion, scorer calibration, or learned-result claims.

Reports and manifests should record:

- answer and thinking token budgets
- short-budget opt-in flags
- `budget_note`
- `promotion_eligible_budget`

## Serving And Steering Architecture

The current 27B workflow uses native Flare graph inputs for steering and fixed observation buffers for diagnostics. Earlier Transformers/vLLM experiments remain available for comparison:

| Phase | Engine | Reason |
|---|---|---|
| Current 27B calibration and measured neuron sweeps | Retained Flare diagnostic graphs | Actual rounded SwiGLU/residual observations and ordinary sampled decode, one active request per V100 |
| Current 27B production steering | Separately prepared native Flare server | Persistent request-local inputs and cache conditioning; independent production/MTP qualification required |
| Earlier extraction, steering and tuning experiments | Hugging Face Transformers | Python hooks, hidden states and custom interventions |
| Earlier review loops and post-ablation serving | vLLM | Serving ablated or merged models |

The diagnostic worker and production server are distinct evidence paths. A diagnostic success does not qualify native cache reuse or speculative decoding. The new Flare path does not depend on Python forward hooks; its reusable implementation is maintained in [Atlas3DSS/flare-local-inference](https://github.com/Atlas3DSS/flare-local-inference), with prominent attribution to [Lyra's neuron-explorer methodology](https://github.com/lyramakesmusic/neuron-explorer).

Example vLLM server:

```bash
source dev_genius/bin/activate
python -m vllm.entrypoints.openai.api_server \
  --model ./skippy_vectors/ablated_model \
  --dtype float16 \
  --gpu-memory-utilization 0.85 \
  --port 8000
```

## Reading Order

For a quick orientation:

1. `SCOTUS.md` for the current judicial-reasoning research status.
2. `reports/scotus_phase5_decision_20260501.md` for a concise decision log on failed/promoted branches.
3. `data/scotus/README.md` for compact artifact provenance.
4. `RESEARCH_NOTES.md` for older personality-baking notes.
5. `archive/INDEX.md` for legacy phase material.

## Citation

```bibtex
@misc{charactercreation2026,
  title  = {Character Creation: Mechanistic Experiments in Personality and Reasoning-Style Steering},
  author = {Atlas3DSS},
  year   = {2026},
  url    = {https://github.com/Atlas3DSS/Character-Creation}
}
```

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*

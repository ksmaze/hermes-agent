# Hermes Agent - Development Guide

Read each area's auto-loaded `AGENTS.md` before editing. `scripts/check`: 12k chars here,
30k per chain. Long form: `apps/docs/content/en/developer-guide/`.

**Never give up on the right solution.**

## Design and review rules

One core serves CLI, TUI, Desktop, web, ACP and messaging. Extend via plugins and skills.

- **Make every effort to keep existing workflows working across updates.** When making
  changes or reviewing PRs, ask: what might users reasonably rely on today, even if it’s
  undocumented? A new prompt can break an unattended job even when the feature still works
  interactively. Take that risk seriously, including for security fixes. Look for a way to
  preserve the workflow and the protection. Weigh any unavoidable disruption against the
  benefit before recommending the change.
- **Per-conversation prompt caching is sacred.** Mutating past context, swapping toolsets,
  reloading memories or rebuilding the system prompt mid-conversation breaks the cached prefix and
  multiplies the user's cost; the ONE exception is context compression. Slash commands that change
  system-prompt state defer to the next session, with an opt-in `--now` (`/skills install --now`).
- **The core is a narrow waist; capability lives at the edges.** Every model tool is sent on
  every API call, so the bar for a new *core* tool is high. New capability should arrive as a
  CLI command + skill, a service-gated tool, or a plugin — not as core surface.

A change to the stock system prompt or `tools[]` fails `tests/ci/test_prompt_surface.py` until
`scripts/ci/prompt_surface.py render` is committed with it, and that snapshot
(`tests/fixtures/prompt_surface/`) needs a hermes-agent-core approval to merge.

## Contribution rubric

Triage sweeper: close only on `implemented_on_main`, `cannot_reproduce` or `incoherent`.
Maintainers decide taste; if unsure, leave open. Examples:
`apps/docs/content/en/developer-guide/contributing.md` § Contribution rubric.

**Wanted:** real bug fixes (repro on `main`, the exact line, the whole class incl. sibling paths);
reach at the edges (adapters, providers, models, UI features) wired into the existing setup UX;
god-file → module refactors; extending before duplicating (3+ PRs in one category → an ABC +
orchestrator); behaviour-contract tests; E2E with real imports against a temp `HERMES_HOME` for
resolution, config, security and I/O changes; salvage by cherry-pick so authorship survives.

**Rejected even when well-built:** hooks with no concrete consumer; new `HERMES_*` env vars for
non-secret config (`.env` is secrets only, behaviour goes in `config.yaml`); a new core tool when
terminal + file or a skill already does the job; `offset`/`limit` pagination on instructional tools;
"fixes" that destroy the feature they secure; outbound telemetry without an opt-in gate;
change-detector tests; plugins that touch core files; third-party products in the core tree (ship a
standalone plugin repo).

**Before you call it a bug,** verify the claim AND the intent (`git log -p -S "<symbol>"`): the
isolation is often the design (profiles are islands on purpose), an absence can be load-bearing,
and a fix that cannot point to the line where the bug manifests has an unverified premise.

**Security:** `SECURITY.md` is the scope authority. A §3.1 finding goes private (GitHub Security
Advisories or security@nousresearch.com), never into a public issue, PR, commit or comment; §3.2
hardening is ordinary public work. Name the §2 boundary crossed, with a repro on `main`.

**Footprint ladder** (take the highest rung that solves it): extend existing code → CLI command +
skill → service-gated tool (`check_fn` answers reachability/opt-in, never per-session surface) →
plugin → MCP server in the catalog → new core tool (fundamental, broadly useful, unreachable
otherwise).

## Development Environment

`source ./activate` (`activate.fish`, `activate.ps1`) provisions and activates the PM environment; pick an isolated `HERMES_HOME`/`HERMES_RUNTIME_DIR` first
(`apps/docs/content/en/reference/package-management.md#developer-workflow`). Tests need the separate test
environment in `CONTRIBUTING.md`. **`python scripts/check`** (`just check`) runs every blocking
lint check CI runs, with CI's pinned tools; `--install-hook pre-push` runs it on every push (re-run
after pulling to refresh the hook). `just` lists every developer command (lefthook calls the same
recipes); a new command is a `scripts/` file plus a recipe. The `HX0xx`/`PS-P0x` rules and their
fixes are in `scripts/code_health/config.py`; `# noqa` does not waive a finding,
`# health: allow <RULE> -- <why>` does.

## Project Structure

The filesystem is canonical. Load-bearing entry points:

```
hermes-agent/
├── run_agent.py          # AIAgent facade; the turn loop lives in agent/turn_*.py
├── cli.py                # HermesCLI (REPL, slash dispatch) + hermes_cli/cli_*_mixin.py
├── persistence/          # storage interface and its sqlite/ backend
├── hermes_constants.py   # get_hermes_home(), display_hermes_home() — profile-aware paths
├── scripts/              # check, run_tests.sh, code_health/, ci/
├── evals/                # live-model A/B and probe harnesses
└── apps/docs/            # Fumadocs docs app
```

**User state:** `~/.hermes/config.yaml` (settings), `.env` (secrets only), `logs/` (`hermes logs`);
all profile-aware via `get_hermes_home()`.

### Packages and Python shape

A topic that outgrows its file becomes a folder: `<stem>/__init__.py` is the **facade** (its
docstring names each module's job, `__all__` is the surface, PEP 562 `__getattr__` only for a
measured startup cost or import hazard it names; no behaviour; `tools/connectors/` is the model),
`<stem>/<topic>.py` holds the code. Flat `<stem>_<topic>.py` siblings (`gateway/run.py`,
`cron/scheduler.py`) stay until touched; add none unless an area AGENTS.md still prescribes one
(`tui_gateway` RPC methods, `tools/` backends). A family folder keeps its ABC/Protocol, one module
per variant and a name → variant table (`terminal_backends/`, its table still in
`backends.py`). Tool folders register from `tool.py`; tests mirror folders.

- **Find code by topic:** `search_files` for `def name` in `<stem>/` and `<stem>_*.py`, not the facade.
- **Imports go at module top:** topic modules import one another, never the facade; a cycle means
  a shared name belongs in a lower module. Patch where the name is looked up.
- **Size and complexity are ratcheted per unit:** new functions CC ≤ 20, ≤ 300 lines, nesting ≤ 6;
  files ≤ 2,000 lines; units already over may only go down (move code into `<stem>/`).
- **Shape:** code imports on 3.11 (no PEP 695 syntax); import has no side effect but tool registration
  and `hermes_constants`' retired-profile-home audit hook (no I/O, threads, config or env reads); input is parsed where it enters into a frozen dataclass, `Enum`,
  `Literal` or the area's wire model (Pydantic in `tui_gateway`); one return shape per function;
  dispatch by table, not `if name ==` ladders; collaborators are objects, not mixins; no module
  constant kept only for tests to patch.
- **No re-export shims for internal moves;** internal paths are not API. Moving a symbol means
  fixing its docs in the same PR (search `apps/docs`, `skills/`, every `AGENTS.md`).

## Rules that apply everywhere

- **No defensive clutter:** no wrappers or `try/except: pass` around code that cannot fail, no flags
  nobody sets, no dead code wired in without E2E proof. Comments keep the WHY, cut the WHAT.
- **Never infer process identity from argv substrings;** use
  `gateway.status.looks_like_gateway_command_line` / `hermes_cli.update_cmd._hermes_holder_subcommand`
  (HX003).
- **Never hardcode `~/.hermes`:** `get_hermes_home()` for paths, `display_hermes_home()` for text
  (HX001). `_get_profiles_root()` is HOME-anchored on purpose.
- **One process serves many profiles.** Code that runs outside a turn (boot probes, eviction,
  tickers, deferred callbacks, RPC methods, thread hops, child spawns) binds the owning profile scope
  explicitly; `os.environ`, module globals and import-time values hold the launch profile's, so an
  unbound read is a silent default-profile leak. Binding points and seams: `gateway/AGENTS.md`
  § Profile scope (HX002/HX004/HX005/HX012, PS-P05/P06).
- **state.db only via `persistence_assembly`** (`persistence/AGENTS.md`).
- **Machine facts and executable lookup go through `hermes_platform`.**
- **Dependencies carry upper bounds** (`>=floor,<next_major`; git URLs and Actions pinned to a SHA);
  after editing `pyproject.toml` run `hermes pm lock` and commit `uv.lock`; never mutate a Hermes
  environment with raw pip/uv.
- **TypeScript (desktop, TUI):** feature-owned nanostores over threaded state, thin route roots,
  narrow hooks and colocated action modules, `interface` for props and shared shapes, table-driven
  dispatch over condition ladders; desktop keeps routes in `src/app`, atoms in `src/store`, pure
  helpers in `src/lib`.
- **Don't add core/plugin crossings:** core never imports a specific bundled plugin, and plugins
  use only the published plugin API (`hermes_cli/data/plugin_api.json`, `ctx`). Existing crossings
  are baselined; `scripts/boundary_lint.py` fails the test suite (not `scripts/check`) on new ones.
- **A new config key or slash command ships with its docs** (`tests/ci/test_docs_drift.py`).
- **Commits and PRs:** rebase onto `main` before merging (a squash from a stale branch silently
  reverts newer fixes); 1–2 invariant tests per fix, proven red on the base.
- **Tests:** always `scripts/run_tests.sh`, never bare `pytest`; behaviour contracts (and
  Hypothesis for property/stateful contracts), never change-detectors or source-reading tests;
  OS-specific code runs on that OS via `@pytest.mark.platforms(...)`, never by faking
  `sys.platform`; never write to `~/.hermes/`.

## Routing Table

| Area | Read | Covers |
|---|---|---|
| `run_agent.py`, `agent/` | `agent/AGENTS.md` | turn phases, message-flow invariants, compression, model/aux resolution, i18n |
| `cli.py`, `hermes_cli/` | `hermes_cli/AGENTS.md` | CLI mixins, slash registry, config system, skins, `hermes update`, profiles / multiplex |
| `gateway/` | `gateway/AGENTS.md` | adapters, message guards, streaming, notifications, token locks, § Profile scope |
| `plugins/platforms/` new adapter | `gateway/platforms/ADDING_A_PLATFORM.md` | step-by-step adapter guide |
| `tools/` | `tools/AGENTS.md` | adding tools, registry, toolsets, delegation, session-scoped surface tools |
| `plugins/`, `hermes_cli/plugins*.py` | `plugins/AGENTS.md` | plugin kinds, native compat contract, in-tree policy, boundary lint |
| `plugin-catalog/` | `plugin-catalog/README.md` | catalog admission rules (mirrored in the developer guide; keep identical) |
| `tui_gateway/`, `ui-tui/` | `tui_gateway/AGENTS.md` | process model, JSON-RPC transport, slash flow |
| `web/`, `hermes_cli/web_routers/` | `web/AGENTS.md` | dashboard embeds the real TUI |
| `apps/desktop/` | `apps/desktop/AGENTS.md`, `apps/desktop/src/AGENTS.md` | state authority, gateway backend contract, slash palette, Bot Mode |
| `skills/`, `optional-skills/`, `agent/curator*.py` | `skills/AGENTS.md` | frontmatter, authoring standards, curator |
| `cron/`, kanban | `cron/AGENTS.md` | scheduler invariants, job fields, kanban dispatcher |
| `tests/` | `tests/AGENTS.md` | runner, placement, Hypothesis, OS markers, `wine2e`, banned shapes |
| `pm/`, `pyproject.toml` | `pm/AGENTS.md` | pinning policy, PM-owned environments, release-age rule |
| `hermes_platform/` | `hermes_platform/AGENTS.md` | host facts, resolvers |
| `acp_adapter/` | `apps/docs/content/en/developer-guide/acp-internals.md` | ACP server for editors |
| `providers/` | `providers/README.md` | `ProviderProfile` registry and ABC |

PR workflow: `CONTRIBUTING.md` (maintainers: the `hermes-agent-dev` skill, not shipped here).

---

s

---

## Fork-Specific Changes (KsMaze Clone)

This clone carries patches that diverge from upstream NousResearch/hermes-agent.
When merging upstream releases, these behaviors must be preserved.

### Custom Provider Enhancements

**Files:** `agent/models_dev.py`, `agent/model_metadata.py`, `hermes_cli/model_switch.py`,
`hermes_cli/config.py`, `run_agent.py`, `gateway/run.py`, `cli.py`

- **Capability overrides** (`agent/models_dev.py`): `get_model_capabilities()` accepts
  a `custom_providers` parameter. Config entries can declare per-model `capabilities`
  (vision, reasoning, tools, streaming) that override `models_dev` defaults. This
  lets private/local models advertise capabilities without a `models_dev` entry.
- **Context length lookup** (`agent/model_metadata.py`): `get_model_context_length()`
  accepts an `agent_config` parameter with `custom_providers` lookup. Custom provider
  entries can declare `context_length` per model.
- **Inline provider switching** (`hermes_cli/model_switch.py`): `/model provider:model`
  syntax resolves named custom provider prefixes (e.g. `newapi:gpt-5.4`).
- **Split grouped providers by api_mode** (`hermes_cli/model_switch.py`): Custom
  providers sharing the same base_url but different `api_mode` are kept as separate
  groups rather than collapsed.
- **Custom provider model exposure** (`hermes_cli/model_switch.py`):
  `list_authenticated_providers()` surfaces custom_providers entries in the /model
  picker, with stable `custom:<name>` slugs.
- **Compression feasibility** (`run_agent.py`): Compression feasibility check passes
  `custom_providers` through so compression works with custom endpoints.
- **Empty credential pool guard** (`hermes_cli/model_switch.py`): Empty suppressed
  credential pools (e.g. Copilot after `hermes auth remove`) don't falsely show
  as authenticated.
- **Valid config fields** (`hermes_cli/config.py`): `capabilities` is recognized as
  a valid field in `custom_providers` entries. (Upstream later added `ssl_ca_cert`
  and `ssl_verify` — both sets are kept.)

### Cron Job Enhancements

**Files:** `cron/jobs.py`, `cron/scheduler.py`, `tools/cronjob_tools.py`

- **Fallback provider chain**: Jobs support a `fallback_providers` list. When the
  primary provider fails (auth error, etc.), the scheduler iterates through fallback
  entries. Per-job fallbacks override the global `fallback_providers` config, which
  in turn overrides the legacy `fallback_model` config.
- **`disabled_toolsets` in cron**: Jobs accept `disabled_toolsets` to reduce token
  overhead by omitting unneeded toolsets from the agent's runtime.
- **`disabled_skills` in cron**: Jobs accept `disabled_skills` to prevent specific
  skills from loading during cron runs.
- **Destructive root rm suppression** (`tools/cronjob_tools.py`): The
  `destructive_root_rm` scanner pattern is disabled to reduce false positives
  during cron job creation/editing.

### Browser Scan Tool

**Files:** `tools/browser_tool.py`, `tools/browser_camofox.py`

- A `browser_scan` tool (`tools/browser_tool.py`) provides read-only page content
  extraction (simplified HTML or plain text) from browser sessions. Lower overhead
  than full browser interaction for content retrieval.

### YOLO Mode Skill Manager

**Files:** `tools/skill_manager_tool.py`

- When YOLO mode is active (env `HERMES_YOLO_MODE=1` or session-level yolo),
  `skill_manage` skip security scanning on skill edits/creates. This allows
  trusted agent workflows to bypass the skills guard without permanently
  disabling it.

### JSON Utility Wrapper

**Files:** `hermes_constants.py`

- A wrapper around `json.dumps`/`json.dump` that defaults to `ensure_ascii=False`
  for correct Unicode handling.

### Merge History

| Date | Upstream Tag | Notes |
|------|-------------|-------|
| 2026-08-07 | v2026.8.3 | 16 conflict files resolved; all local behaviors preserved |
| 2026-06 | v2026.6.5 | Previous merge |
| 2026-05 | v2026.5.16 | Previous merge |
| 2026-05 | v2026.5.7 | Previous merge |
| 2026-04 | v2026.4.30 | Previous merge |
| 2026-04 | v2026.4.16 | Previous merge |
| 2026-04 | v2026.4.13 | Previous merge |

### Local plugins replacing dropped fork patches (v1.1.0 merge)

Upstream v1.1.0 (`68500d9ff94`) deleted the entire built-in browser tool stack
(`browser_navigate/snapshot/click/type/scroll/back/press/get_images/vision/console`,
`tools/browser_camofox*.py`, and every module serving them); `tools/browser_tool.py` is now an
11-line old-updater compatibility stub. The fork's Camofox backend + `browser_scan` now live in
**local user plugins** (not repo patches, so upstream merges never conflict with them):

- `~/.hermes/plugins/camofox/` — KsMaze's own Camofox plugin (vendored from the fork's pre-v1.1.0
  `tools/browser_camofox.py` + the fork's `browser_scan`), registers the 11 `browser_*` tools in
  the `camofox` toolset against `CAMOFOX_URL`. Deliberately NOT the official catalog `camofox`
  plugin. The directory name `camofox` satisfies the left-core migration row, so
  `hermes update`/startup will not install the catalog plugin.
- `~/.hermes/plugins/model-providers/custom-capabilities/` — model-provider plugin overriding the
  bundled `custom` profile: exposes `custom_providers[].models.<id>` / `providers.<name>.models.<id>`
  `context_length` + `capabilities.{vision,reasoning,tools}` through
  `ProviderProfile.model_capabilities` and `get_model_context_length()`. Subclasses the bundled
  `CustomProfile`, so upstream wire behavior is inherited; dynamic `dict` view reads config per
  call (mtime-cached).

## Fork-Specific Changes (KsMaze)

This checkout carries local fork behavior that must be preserved when merging
upstream release tags.

### Custom provider and model metadata

- `agent/models_dev.py` supports both upstream `model_overrides` and the fork's
  inline custom-provider metadata. Keep the merged API surface:
  `get_model_capabilities()` / `get_model_info()` accept upstream
  `allow_network=` plus fork `custom_providers=` and `base_url=`.
- Capability precedence is: models.dev catalog → upstream `model_overrides`
  (explicit entries patch catalog models; `_default` fills catalog misses) →
  fork inline `custom_providers[].models.<id>.context_length/capabilities`,
  which wins for fields it sets.
- Preserve fork-only `ModelCapabilities.supports_streaming`; inline
  `capabilities.streaming` sets it.
- Preserve custom-provider UX in `hermes_cli/model_switch.py`: inline
  `provider:model` routing, configured-provider exact matching, current-provider
  slug routing, custom provider grouping by endpoint/credential/api_mode/headers,
  and cached/live model discovery behavior.

### Cron jobs

- Cron jobs intentionally expose per-job `model`, `provider`, `base_url`, and
  `fallback_providers` pins through `tools/cronjob_tools.py`; this fork differs
  from upstream's narrower agent-facing schema.
- Preserve `normalize_job_fallback_providers()`, `_resolve_job_fallback_providers()`,
  per-job profile normalization, and the invariant that job-specific fallback
  lists win over global fallback config. An explicit empty job fallback list means
  “disable fallbacks for this job”.
- Preserve `disabled_skills` support via `get_effective_disabled_skill_names()`
  in cron/prompt-building paths.

### Tools and utilities

- Preserve `browser_scan` registration and scanner integration.
- Preserve skill-manager YOLO behavior: `is_current_session_yolo_enabled()` can
  bypass security scanning in the edit/create paths.
- Preserve `hermes_constants.json_dumps/json_dump` wrappers with
  `ensure_ascii=False` default.

### Merge history

| Date | Upstream tag | Notes |
|------|--------------|-------|
| 2026-09-02 | v2026.8.31 | Merged upstream official `model_overrides` while preserving fork inline custom-provider capabilities, cron job model/fallback pins, browser_scan, skill-manager YOLO behavior, and JSON Unicode wrappers. |
| 2026-12-24 | v1.1.0 | 22 conflict files resolved. Preserved all fork custom-provider, cron fallback/model-pin, skill-manager YOLO, disabled-skills, and JSON Unicode behaviors. Dropped `browser_scan` (upstream deleted the whole built-in browser stack). Gateway `/model` and CLI `/model` now use upstream's refactored `slash_commands_model.py` / `cli_model_switch_mixin.py` paths. |


.PHONY: t3d t3d-traced a1 a1-traced a2 a2-traced a3 a3-traced a4 a4-traced a4-rebuild ui ui-traced langfuse-up

BRIEF ?=
QUALITY ?=
REQUIREMENTS ?=
STRICT_ACCEPTANCE ?=
SEED ?=
OUTPUT ?=
STOP_AFTER ?=
RESUME ?=
MAX_SECONDS ?=
MAX_TRIANGLES ?=
MAX_MAP_SIZE ?=
DRY_RUN ?=
TARGET ?=
EDIT_SCOPE ?=
SET ?=
SCENE ?=
MODE ?=
VERIFY_ROUND_TRIP ?=
# Keep the raw values out of the recipe shell; each a4 target exports them
# verbatim into the launcher's environment instead.
unexport BRIEF QUALITY REQUIREMENTS STRICT_ACCEPTANCE SEED OUTPUT STOP_AFTER RESUME MAX_SECONDS MAX_TRIANGLES MAX_MAP_SIZE DRY_RUN TARGET EDIT_SCOPE SET SCENE MODE VERIFY_ROUND_TRIP

t3d:
	@exec uv run --locked --python 3.12 python scripts/t3d.py

t3d-traced:
	@exec uv run --locked --python 3.12 --extra tracing --env-file out/langfuse/client.env python scripts/t3d.py

a1:
	@exec uv run --locked --python 3.12 python scripts/t3d.py a1

a1-traced:
	@exec uv run --locked --python 3.12 --extra tracing --env-file out/langfuse/client.env python scripts/t3d.py a1

a2:
	@exec uv run --locked --python 3.12 python scripts/t3d.py a2

a2-traced:
	@exec uv run --locked --python 3.12 --extra tracing --env-file out/langfuse/client.env python scripts/t3d.py a2

a3:
	@exec uv run --locked --python 3.12 python scripts/t3d.py a3

a3-traced:
	@exec uv run --locked --python 3.12 --extra tracing --env-file out/langfuse/client.env python scripts/t3d.py a3

# Local loopback tracing targets record full redacted input/output by default.
# Override with SHAPEFORGE_TRACE_CONTENT=0 for metadata-only traces.
t3d-traced a1-traced a2-traced a3-traced a4-traced ui-traced: export SHAPEFORGE_TRACE_CONTENT := $(or $(value SHAPEFORGE_TRACE_CONTENT),1)

# Literal values only: make never pastes these into a shell recipe, so quotes,
# spaces and `$(...)` reach the launcher unchanged and cannot run a command.
a4: export T3D_BRIEF := $(value BRIEF)
a4: export T3D_QUALITY := $(value QUALITY)
a4: export T3D_REQUIREMENTS := $(value REQUIREMENTS)
a4: export T3D_STRICT_ACCEPTANCE := $(value STRICT_ACCEPTANCE)
a4: export T3D_SEED := $(value SEED)
a4: export T3D_OUTPUT := $(value OUTPUT)
a4: export T3D_STOP_AFTER := $(value STOP_AFTER)
a4: export T3D_RESUME := $(value RESUME)
a4: export T3D_MAX_SECONDS := $(value MAX_SECONDS)
a4: export T3D_MAX_TRIANGLES := $(value MAX_TRIANGLES)
a4: export T3D_MAX_MAP_SIZE := $(value MAX_MAP_SIZE)
a4: export T3D_DRY_RUN := $(value DRY_RUN)
a4: export T3D_TARGET := $(value TARGET)
a4: export T3D_EDIT_SCOPE := $(value EDIT_SCOPE)
a4: export T3D_SET := $(value SET)
a4:
	@exec uv run --locked --python 3.12 python scripts/t3d.py a4

a4-traced: export T3D_BRIEF := $(value BRIEF)
a4-traced: export T3D_QUALITY := $(value QUALITY)
a4-traced: export T3D_REQUIREMENTS := $(value REQUIREMENTS)
a4-traced: export T3D_STRICT_ACCEPTANCE := $(value STRICT_ACCEPTANCE)
a4-traced: export T3D_SEED := $(value SEED)
a4-traced: export T3D_OUTPUT := $(value OUTPUT)
a4-traced: export T3D_STOP_AFTER := $(value STOP_AFTER)
a4-traced: export T3D_RESUME := $(value RESUME)
a4-traced: export T3D_MAX_SECONDS := $(value MAX_SECONDS)
a4-traced: export T3D_MAX_TRIANGLES := $(value MAX_TRIANGLES)
a4-traced: export T3D_MAX_MAP_SIZE := $(value MAX_MAP_SIZE)
a4-traced: export T3D_DRY_RUN := $(value DRY_RUN)
a4-traced: export T3D_TARGET := $(value TARGET)
a4-traced: export T3D_EDIT_SCOPE := $(value EDIT_SCOPE)
a4-traced: export T3D_SET := $(value SET)
a4-traced:
	@exec uv run --locked --python 3.12 --extra tracing --env-file out/langfuse/client.env python scripts/t3d.py a4

a4-rebuild: export T3D_SCENE := $(value SCENE)
a4-rebuild: export T3D_MODE := $(value MODE)
a4-rebuild: export T3D_OUTPUT := $(value OUTPUT)
a4-rebuild: export T3D_QUALITY := $(value QUALITY)
a4-rebuild: export T3D_VERIFY_ROUND_TRIP := $(value VERIFY_ROUND_TRIP)
a4-rebuild: export T3D_TARGET := $(value TARGET)
a4-rebuild: export T3D_EDIT_SCOPE := $(value EDIT_SCOPE)
a4-rebuild: export T3D_SET := $(value SET)
a4-rebuild: export T3D_DRY_RUN := $(value DRY_RUN)
a4-rebuild:
	@exec uv run --locked --python 3.12 python -c 'import os, sys; from shapeforge.cli import main; argv=["assembly-rebuild"]; (argv.append(os.environ["T3D_SCENE"]) if os.environ.get("T3D_SCENE") else None); (argv.extend(["-o", os.environ["T3D_OUTPUT"]]) if os.environ.get("T3D_OUTPUT") else None); (argv.extend(["--mode", os.environ["T3D_MODE"]]) if os.environ.get("T3D_MODE") else None); (argv.extend(["--quality", os.environ["T3D_QUALITY"]]) if os.environ.get("T3D_QUALITY") else None); (argv.append("--verify-round-trip") if os.environ.get("T3D_VERIFY_ROUND_TRIP") in ("1","true","yes") else None); (argv.append("--dry-run") if os.environ.get("T3D_DRY_RUN") in ("1","true","yes") else None); [argv.extend(["--target", t.strip()]) for t in os.environ.get("T3D_TARGET","").split(",") if t.strip()]; (argv.extend(["--edit-scope", os.environ["T3D_EDIT_SCOPE"]]) if os.environ.get("T3D_EDIT_SCOPE") else None); [argv.extend(["--set", s.strip()]) for s in os.environ.get("T3D_SET","").split(";") if s.strip()]; raise SystemExit(main(argv))'

UI_HOST ?= 127.0.0.1
UI_PORT ?= 7860
UI_OUTPUT ?= out/ui
UI_OPEN ?=
unexport UI_HOST UI_PORT UI_OUTPUT UI_OPEN

ui: export SF_UI_HOST := $(value UI_HOST)
ui: export SF_UI_PORT := $(value UI_PORT)
ui: export SF_UI_OUTPUT := $(value UI_OUTPUT)
ui: export SF_UI_OPEN := $(value UI_OPEN)
ui:
	@exec uv run --locked --python 3.12 --extra ui python -c 'import os, sys; from shapeforge.cli import main; argv=["ui", "--host", os.environ["SF_UI_HOST"], "--port", os.environ["SF_UI_PORT"], "--output-dir", os.environ["SF_UI_OUTPUT"]]; (argv.append("--open") if os.environ.get("SF_UI_OPEN", "").lower() in ("1","true","yes") else None); sys.exit(main(argv))'

ui-traced: export SF_UI_HOST := $(value UI_HOST)
ui-traced: export SF_UI_PORT := $(value UI_PORT)
ui-traced: export SF_UI_OUTPUT := $(value UI_OUTPUT)
ui-traced: export SF_UI_OPEN := $(value UI_OPEN)
ui-traced:
	@exec uv run --locked --python 3.12 --extra ui --extra tracing --env-file out/langfuse/client.env python -c 'import os, sys; from shapeforge.cli import main; argv=["ui", "--host", os.environ["SF_UI_HOST"], "--port", os.environ["SF_UI_PORT"], "--output-dir", os.environ["SF_UI_OUTPUT"]]; (argv.append("--open") if os.environ.get("SF_UI_OPEN", "").lower() in ("1","true","yes") else None); sys.exit(main(argv))'

langfuse-up:
	@sh scripts/langfuse.sh

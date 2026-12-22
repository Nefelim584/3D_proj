.PHONY: t3d t3d-traced a1 a1-traced a2 a2-traced a3 a3-traced a4 a4-traced langfuse-up

BRIEF ?=
QUALITY ?=
REQUIREMENTS ?=
STRICT_ACCEPTANCE ?=
SEED ?=
OUTPUT ?=
# Keep the raw values out of the recipe shell; each a4 target exports them
# verbatim into the launcher's environment instead.
unexport BRIEF QUALITY REQUIREMENTS STRICT_ACCEPTANCE SEED OUTPUT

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
t3d-traced a1-traced a2-traced a3-traced a4-traced: export SHAPEFORGE_TRACE_CONTENT := $(or $(value SHAPEFORGE_TRACE_CONTENT),1)

# Literal values only: make never pastes these into a shell recipe, so quotes,
# spaces and `$(...)` reach the launcher unchanged and cannot run a command.
a4: export T3D_BRIEF := $(value BRIEF)
a4: export T3D_QUALITY := $(value QUALITY)
a4: export T3D_REQUIREMENTS := $(value REQUIREMENTS)
a4: export T3D_STRICT_ACCEPTANCE := $(value STRICT_ACCEPTANCE)
a4: export T3D_SEED := $(value SEED)
a4: export T3D_OUTPUT := $(value OUTPUT)
a4:
	@exec uv run --locked --python 3.12 python scripts/t3d.py a4

a4-traced: export T3D_BRIEF := $(value BRIEF)
a4-traced: export T3D_QUALITY := $(value QUALITY)
a4-traced: export T3D_REQUIREMENTS := $(value REQUIREMENTS)
a4-traced: export T3D_STRICT_ACCEPTANCE := $(value STRICT_ACCEPTANCE)
a4-traced: export T3D_SEED := $(value SEED)
a4-traced: export T3D_OUTPUT := $(value OUTPUT)
a4-traced:
	@exec uv run --locked --python 3.12 --extra tracing --env-file out/langfuse/client.env python scripts/t3d.py a4

langfuse-up:
	@sh scripts/langfuse.sh

.PHONY: t3d t3d-traced a1 a1-traced a2 a2-traced langfuse-up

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

langfuse-up:
	@sh scripts/langfuse.sh

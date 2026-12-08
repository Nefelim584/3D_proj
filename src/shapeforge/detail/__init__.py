"""ShapeForge Detail Pipeline — post-process .blend files with Geometry Nodes detail."""

# Lazy imports - bpy only available inside Blender
def _lazy_import():
    from .bark import add_bark_displacement
    from .grass import add_grass_particles
    from .leaves import add_leaf_instancing
    from .moss import add_moss_on_vertical
    from .pipeline import detail_pipeline
    return {
        "add_bark_displacement": add_bark_displacement,
        "add_leaf_instancing": add_leaf_instancing,
        "add_grass_particles": add_grass_particles,
        "add_moss_on_vertical": add_moss_on_vertical,
        "detail_pipeline": detail_pipeline,
    }

__all__ = [
    "add_bark_displacement",
    "add_leaf_instancing",
    "add_grass_particles",
    "add_moss_on_vertical",
    "detail_pipeline",
]
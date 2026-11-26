"""Detail Pipeline — post-process .blend with Geometry Nodes / Particles."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path


class DetailLevel(StrEnum):
    NONE = "none"
    LOW = "low"       # Bark only
    MEDIUM = "medium" # Bark + leaves + grass
    HIGH = "high"     # All + moss + branch curves


def detail_pipeline(
    blend_path: Path,
    output_path: Path | None = None,
    level: DetailLevel = DetailLevel.MEDIUM,
    bark_scale: float = 50.0,
    bark_detail: float = 8.0,
    bark_strength: float = 0.02,
    leaf_density: float = 20.0,
    leaf_scale: float = 1.0,
    grass_density: float = 5000.0,
    grass_length: float = 0.15,
) -> Path:
    """Post-process a .blend file with Geometry Nodes detail modifiers.
    
    Args:
        blend_path: Path to input .blend file
        output_path: Path to save detailed .blend (default: overwrite input)
        level: Detail level to apply
        bark_scale: Noise scale for bark displacement
        bark_detail: Noise detail for bark
        bark_strength: Displacement strength for bark
        leaf_density: Points per m² for leaf instancing
        leaf_scale: Scale multiplier for leaves
        grass_density: Grass blades per m²
        grass_length: Grass blade length in meters
    
    Returns:
        Path to output .blend file
    """
    import bpy
    
    if output_path is None:
        output_path = blend_path
    
    # Load the blend file
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    
    # Find objects by naming patterns
    trunk_objects = [o for o in bpy.data.objects if o.name.startswith("trunk")]
    crown_objects = [o for o in bpy.data.objects if o.name.startswith("crown_layer")]
    ground_objects = [o for o in bpy.data.objects if o.name in ("ground", "Ground") or "ground" in o.name.lower()]
    fence_objects = [o for o in bpy.data.objects if "fence" in o.name.lower() or "post" in o.name.lower()]
    branch_objects = [o for o in bpy.data.objects if "branch_stub" in o.name.lower()]
    
    # Apply detail based on level
    if level in (DetailLevel.LOW, DetailLevel.MEDIUM, DetailLevel.HIGH):
        # Bark on trunks
        for obj in trunk_objects:
            from shapeforge.detail.bark import add_bark_displacement
            add_bark_displacement(obj, scale=50.0, detail=8.0, strength=0.02)
        
        if level in (DetailLevel.MEDIUM, DetailLevel.HIGH):
            # Leaves on crown layers
            for obj in crown_objects:
                # Would add leaf instancing here
                pass
            
            # Grass on ground
            for obj in ground_objects:
                from shapeforge.detail.grass import add_grass_particles
                add_grass_particles(obj, density=5000.0, length=0.15)
        
        if level == DetailLevel.HIGH:
            # Moss on vertical surfaces (fence posts, etc.)
            for obj in fence_objects:
                # Would add moss here
                pass
            
            # Branch curves on stubs
            for obj in branch_objects:
                # Would convert stubs to curves with taper
                pass
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path))
    
    return output_path
"""Grass particles on ground via Particle System."""

from __future__ import annotations

import bpy


def add_grass_particles(
    obj: bpy.types.Object,
    density: float = 1000.0,
    length: float = 0.1,
    clump_factor: float = 0.3,
    seed: int = 42,
) -> None:
    """Add grass particle system to ground object."""
    if obj.type != "MESH":
        return
    
    # Add particle system
    obj.modifiers.new(name="SF_Grass", type="PARTICLE_SYSTEM")
    psys = obj.particle_systems[-1]
    psys.settings.name = "SF_GrassSettings"
    settings = psys.settings
    
    settings.type = "HAIR"
    settings.count = int(density)
    settings.hair_length = length
    settings.use_advanced_hair = True
    
    # Emission
    settings.emit_from = "FACE"
    settings.use_emit_random = True
    
    # Hair shape
    settings.render_type = "PATH"
    settings.use_rotation_instance = True
    settings.use_rotation_dupli = True
    
    # Children (clumping)
    settings.child_type = "INTERPOLATED"
    settings.child_nbr = 20
    settings.clump_factor = clump_factor
    settings.roughness_1 = 0.1
    settings.roughness_2 = 0.05
    settings.roughness_end = 0.1
    settings.kink_frequency = 2.0
    settings.kink_amplitude = 0.1
    settings.kink_shape = 0.5
    
    # Physics
    settings.physics_type = "NO"
    
    # Render
    settings.render_type = "PATH"
    settings.render_step = 4
    
    # Seed
    settings.seed = seed
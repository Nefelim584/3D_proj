"""PBR material definition with explicit physical parameters."""

from pydantic import BaseModel, Field, field_validator

from photo_to_3d.materials.color import ColorConverter


class PBRMaterial(BaseModel):
    """Specification of a Physically Based Rendering (PBR) surface material."""

    name: str = Field(min_length=1)
    base_color_hex: str = "#808080"
    roughness: float = Field(default=0.5, ge=0.0, le=1.0, description="Surface microroughness [0=glossy, 1=matte]")
    metallic: float = Field(default=0.0, ge=0.0, le=1.0, description="Conductivity/metallicity [0=dielectric, 1=metal]")
    transmission: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Optical transparency [0=opaque, 1=transmissive]"
    )
    ior: float = Field(default=1.45, ge=1.0, le=3.0, description="Index of refraction (e.g. 1.45 for glass/plastics)")
    alpha: float = Field(default=1.0, ge=0.0, le=1.0, description="Surface opacity")

    @field_validator("base_color_hex")
    @classmethod
    def validate_hex(cls, value: str) -> str:
        srgb = ColorConverter.hex_to_srgb(value)
        return ColorConverter.srgb_to_hex(srgb)

    def get_linear_base_color(self) -> tuple[float, float, float, float]:
        """Returns the base color converted to photometric Linear RGBA for Blender shaders."""
        return ColorConverter.hex_to_linear_rgba(self.base_color_hex, alpha=self.alpha)

    def get_srgb_base_color(self) -> tuple[float, float, float]:
        """Returns the base color as normalized sRGB channels [0.0, 1.0]."""
        return ColorConverter.hex_to_srgb(self.base_color_hex)

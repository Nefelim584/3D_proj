"""Strict schema shared by graph headers and trusted operation modules."""

from pydantic import BaseModel, ConfigDict


class RecipeModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)

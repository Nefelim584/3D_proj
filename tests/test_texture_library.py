"""F23 unit, contract, security, budget, cache, offline-bundle and CLI tests for the PBR texture library."""

from __future__ import annotations

import io
import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from shapeforge.blender.profile import AssemblyProfile, ProfileError, validate_request
from shapeforge.cli import main as cli_main
from shapeforge.material_graph import (
    CoatingLayer,
    MaterialGraphError,
    compile_texture_set_material,
    parse_material_graph,
    validate_material_graph,
    validate_physical_consistency,
)
from shapeforge.texture_library import (
    RedistributionBlockedError,
    TextureCache,
    TextureIndex,
    TextureLibraryError,
    TextureSelection,
    TextureSet,
    build_llm_texture_shortlist,
    download_ambientcg_set,
    download_polyhaven_set,
    import_ambientcg_dir,
    import_polyhaven_dir,
    import_texture_dir,
    inspect_image_file,
    load_portable_bundle,
    normalize_channel_filename,
    package_portable_bundle,
    parse_texture_selection,
    resolve_texture_paths,
    texture_image_id,
    texture_selection_schema,
)

REPO_OAK_DIR = Path(__file__).resolve().parents[1] / "src" / "shapeforge" / "textures" / "oak_veneer_01"


# --------------------------------------------------------------------------- Helpers


def _write_rgb_png(path: Path, size: tuple[int, int], rgb: tuple[int, int, int], *, gradient: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, rgb)
    if gradient:
        px = img.load()
        w, h = size
        for y in range(h):
            for x in range(w):
                dx = (x * 40) // max(1, w - 1)
                px[x, y] = (
                    min(255, max(0, rgb[0] + dx - 20)),
                    min(255, max(0, rgb[1] + ((y * 20) // max(1, h - 1)) - 10)),
                    rgb[2],
                )
    img.save(path, format="PNG")
    return path


def _write_gray_png(path: Path, size: tuple[int, int], value: int, *, gradient: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("L", size, value)
    if gradient:
        px = img.load()
        w, h = size
        for y in range(h):
            for x in range(w):
                px[x, y] = min(255, max(0, value + ((x * 50) // max(1, w - 1)) - 25))
    img.save(path, format="PNG")
    return path


def _png_bytes(size: tuple[int, int], color: tuple[int, int, int] | int) -> bytes:
    buf = io.BytesIO()
    if isinstance(color, int):
        Image.new("L", size, color).save(buf, format="PNG")
    else:
        Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _make_synthetic_set(
    root: Path,
    name: str,
    *,
    base_rgb: tuple[int, int, int] = (140, 100, 70),
    normal_suffix: str = "nor_gl",
    use_glossiness: bool = False,
    include_orm: bool = False,
    orm_name: str = "orm",
    size: tuple[int, int] = (64, 64),
) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    _write_rgb_png(d / f"{name}_diff_1k.png", size, base_rgb, gradient=True)
    if use_glossiness:
        _write_gray_png(d / f"{name}_gloss_1k.png", size, 200, gradient=True)
    else:
        _write_gray_png(d / f"{name}_rough_1k.png", size, 130, gradient=True)
    # Valid tangent-space normal map (blue near 255, slight X/Y variation).
    _write_rgb_png(d / f"{name}_{normal_suffix}_1k.png", size, (128, 128, 250), gradient=True)
    if include_orm:
        # R=AO(220), G=Roughness(110), B=Metallic(235)
        _write_rgb_png(d / f"{name}_{orm_name}_1k.png", size, (220, 110, 235), gradient=True)
    return d


# --------------------------------------------------------------------------- 1. Real Poly Haven asset import


def test_import_real_polyhaven_oak_veneer_records_complete_contract() -> None:
    """F23 #1 + #2: import real 2K oak_veneer_01 maps with RU/EN tags, CC0-1.0, hashes and missing maps."""
    assert REPO_OAK_DIR.is_dir()
    tset = import_polyhaven_dir(REPO_OAK_DIR, metadata={"tile_size_m": [0.6, 0.6]})

    assert tset.id == "oak_veneer_01"
    assert tset.category == "wood"
    assert "oak" in tset.tags_en and "wood" in tset.tags_en
    assert "дуб" in tset.tags_ru and "дерево" in tset.tags_ru
    assert tset.license.spdx == "CC0-1.0"
    assert tset.license.proven is True
    assert tset.license.redistributable is True
    assert tset.tile_size_m == (0.6, 0.6)
    assert tset.resolutions == (2048,)
    assert tset.normal_convention == "opengl"
    assert set(tset.maps) == {"base_color", "roughness", "normal"}
    assert set(tset.missing_maps) == {"metallic", "ao", "height"}
    assert not tset.has_ambiguity
    assert not tset.provenance_warnings
    for role, cmap in tset.maps.items():
        assert len(cmap.sha256) == 64
        assert cmap.colorspace == ("sRGB" if role == "base_color" else "Non-Color")

    # Round-trip dict serialization preserves exact metadata & verifies files.
    rebuilt = TextureSet.from_dict(tset.to_dict(portable=False))
    assert rebuilt == tset
    rebuilt.verify_files()


# --------------------------------------------------------------------------- 2. Channel normalization & ambiguity


@pytest.mark.parametrize(
    ("filename", "role", "normal_conv", "invert", "packed", "ambiguous"),
    [
        ("oak_veneer_01_diff_2k.jpg", "base_color", None, False, None, False),
        ("Wood049_2K-JPG_Color.jpg", "base_color", None, False, None, False),
        ("oak_veneer_01_rough_2k.jpg", "roughness", None, False, None, False),
        ("ceramic_tile_glossiness_1k.png", "glossiness", None, True, None, False),
        ("oak_veneer_01_nor_gl_2k.jpg", "normal", "opengl", False, None, False),
        ("Wood049_2K-JPG_NormalDX.jpg", "normal", "directx", False, None, False),
        ("mystery_normal_1k.png", "normal", "ambiguous", False, None, True),
        ("steel_arm_1k.png", "orm", None, False, ("ao", "roughness", "metallic"), False),
        ("steel_rma_1k.png", "orm", None, False, ("roughness", "metallic", "ao"), False),
        ("steel_mra_1k.png", "orm", None, False, ("metallic", "roughness", "ao"), False),
        ("metal_ao_1k.png", "ao", None, False, None, False),
        ("stone_disp_2k.png", "height", None, False, None, False),
        ("unrecognized_layer_01.png", "ambiguous", None, False, None, True),
    ],
)
def test_channel_filename_normalization_distinguishes_conventions_and_flags_ambiguity(
    filename: str,
    role: str,
    normal_conv: str | None,
    invert: bool,
    packed: dict[str, str] | None,
    ambiguous: bool,
) -> None:
    """F23 #3: distinguish glossiness/roughness, OpenGL/DirectX normal, packed ORM/RMA/MRA, never guess."""
    parsed = normalize_channel_filename(filename)
    assert parsed["role"] == role
    assert parsed["normal_convention"] == normal_conv
    assert parsed["invert_to_roughness"] is invert
    assert parsed["packed_channels"] == packed
    assert parsed["ambiguous"] is ambiguous


def test_import_preserves_ambiguous_files_without_guessing(tmp_path: Path) -> None:
    d = _make_synthetic_set(tmp_path, "mixed_wood", normal_suffix="normal")
    _write_rgb_png(d / "mystery_map.png", (32, 32), (100, 100, 100))

    tset = import_texture_dir(d, metadata={"license": "CC0-1.0"})
    assert tset.normal_convention == "ambiguous"
    assert tset.has_ambiguity is True
    assert any(entry["path"] == "mystery_map.png" for entry in tset.ambiguous_files)
    assert any("ambiguous" in w for w in tset.provenance_warnings)

    # Compiling an ambiguous texture set into a shader MUST fail loudly instead of guessing.
    with pytest.raises(MaterialGraphError, match="ambiguous"):
        compile_texture_set_material(tset)


# --------------------------------------------------------------------------- 3. Security, swapped channels & budgets


def test_swapped_channel_rejected_loudly_on_import(tmp_path: Path) -> None:
    """F23 Acceptance: a swapped channel (dark albedo or 1-channel map posing as normal, or 1-ch ORM) fails loudly."""
    d_bad_norm = tmp_path / "swapped_normal"
    _write_rgb_png(d_bad_norm / "swapped_diff_1k.png", (32, 32), (140, 100, 70))
    # Dark brown albedo mistakenly named as normal_gl (blue channel ~30, not a tangent-space normal!).
    _write_rgb_png(d_bad_norm / "swapped_nor_gl_1k.png", (32, 32), (90, 50, 30))
    with pytest.raises(TextureLibraryError, match="swapped"):
        import_texture_dir(d_bad_norm)

    d_gray_norm = tmp_path / "gray_normal"
    _write_gray_png(d_gray_norm / "gray_nor_gl_1k.png", (32, 32), 128)
    with pytest.raises(TextureLibraryError, match="RGB"):
        import_texture_dir(d_gray_norm)

    d_bad_orm = tmp_path / "gray_orm"
    _write_gray_png(d_bad_orm / "bad_orm_1k.png", (32, 32), 128)
    with pytest.raises(TextureLibraryError, match=r"3\+ channels"):
        import_texture_dir(d_bad_orm)


def test_path_traversal_symlink_escape_corrupt_image_and_unpack_budget_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F23 #4: enforce format, unpack/dimension ceiling, path confinement and symlink safety."""
    inside = tmp_path / "inside"
    outside = tmp_path / "outside"
    inside.mkdir()
    outside.mkdir()
    secret = _write_rgb_png(outside / "secret_diff.png", (32, 32), (200, 100, 50))

    # Escaping relative path rejected.
    with pytest.raises(TextureLibraryError, match="escapes texture root"):
        inspect_image_file(outside / "secret_diff.png", inside)

    # Symlink escaping root rejected.
    link = inside / "escape_diff.png"
    os.symlink(secret, link)
    with pytest.raises(TextureLibraryError, match="escapes texture root"):
        inspect_image_file(link, inside)

    # Corrupt / non-image file with .png suffix rejected.
    corrupt = inside / "corrupt_diff.png"
    corrupt.write_bytes(b"not a real png file at all")
    with pytest.raises(TextureLibraryError, match="corrupt or unreadable"):
        inspect_image_file(corrupt, inside)

    # Unsupported extension rejected.
    exe = inside / "payload.exe"
    exe.write_bytes(b"MZ")
    with pytest.raises(TextureLibraryError, match="unsupported image suffix"):
        inspect_image_file(exe, inside)

    # Decompression-bomb / dimension budget ceiling enforced BEFORE decoding.
    valid = _write_rgb_png(inside / "big_diff.png", (128, 128), (120, 120, 120))
    monkeypatch.setattr("shapeforge.texture_library.MAX_IMAGE_SIDE", 64)
    with pytest.raises(TextureLibraryError, match="exceeds 64px ceiling"):
        inspect_image_file(valid, inside)


def test_unproven_license_and_missing_maps_flagged_separately(tmp_path: Path) -> None:
    """F23 #4: missing maps and unproven redistribution rights are reported separately."""
    d = tmp_path / "custom_plaster"
    _write_rgb_png(d / "custom_plaster_diff_1k.png", (32, 32), (210, 205, 195))
    tset = import_texture_dir(d)
    assert tset.license.proven is False
    assert tset.license.redistributable is None
    assert "roughness" in tset.missing_maps
    assert "normal" in tset.missing_maps
    assert any("unproven redistribution rights" in w for w in tset.provenance_warnings)


# --------------------------------------------------------------------------- 4. Explicit opt-in downloads


def test_downloads_are_strictly_explicit_and_never_implicit(tmp_path: Path) -> None:
    """F23 #2: downloading Poly Haven / ambientCG is a separate explicit action, never implicit."""
    called = False

    def spy_fetch(url: str) -> bytes:
        nonlocal called
        called = True
        return b""

    with pytest.raises(TextureLibraryError, match="explicit_download=True"):
        download_polyhaven_set("oak_veneer_01", tmp_path / "ph", fetcher=spy_fetch)
    with pytest.raises(TextureLibraryError, match="explicit_download=True"):
        download_ambientcg_set("Wood049", tmp_path / "acg", fetcher=spy_fetch)
    assert called is False


def test_explicit_polyhaven_and_ambientcg_downloads_work_offline_with_fetcher(tmp_path: Path) -> None:
    diff_png = _png_bytes((32, 32), (160, 110, 75))
    rough_png = _png_bytes((32, 32), 140)
    nor_gl_png = _png_bytes((32, 32), (128, 128, 250))
    nor_dx_png = _png_bytes((32, 32), (128, 128, 250))

    # Poly Haven manifest + map fetcher.
    ph_manifest = json.dumps({
        "Diffuse": {"1k": {"png": {"url": "https://dl.polyhaven.org/oak_diff_1k.png"}}},
        "Rough": {"1k": {"png": {"url": "https://dl.polyhaven.org/oak_rough_1k.png"}}},
        "nor_gl": {"1k": {"png": {"url": "https://dl.polyhaven.org/oak_nor_gl_1k.png"}}},
    }).encode()
    ph_urls = {
        "https://api.polyhaven.com/files/oak_test": ph_manifest,
        "https://dl.polyhaven.org/oak_diff_1k.png": diff_png,
        "https://dl.polyhaven.org/oak_rough_1k.png": rough_png,
        "https://dl.polyhaven.org/oak_nor_gl_1k.png": nor_gl_png,
    }
    ph_set = download_polyhaven_set(
        "oak_test",
        tmp_path / "ph_oak",
        resolution="1k",
        explicit_download=True,
        fetcher=lambda url: ph_urls[url],
    )
    assert ph_set.license.spdx == "CC0-1.0"
    assert ph_set.license.proven is True
    assert ph_set.normal_convention == "opengl"
    assert set(ph_set.maps) == {"base_color", "roughness", "normal"}

    # ambientCG zip fetcher.
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("Wood049_1K-PNG_Color.png", diff_png)
        zf.writestr("Wood049_1K-PNG_Roughness.png", rough_png)
        zf.writestr("Wood049_1K-PNG_NormalDX.png", nor_dx_png)
    acg_zip = zbuf.getvalue()
    acg_set = download_ambientcg_set(
        "Wood049",
        tmp_path / "acg_wood",
        resolution="1K-PNG",
        explicit_download=True,
        fetcher=lambda _url: acg_zip,
    )
    assert acg_set.license.spdx == "CC0-1.0"
    assert acg_set.normal_convention == "directx"
    assert set(acg_set.maps) == {"base_color", "roughness", "normal"}

    # ambientCG archive traversal attempt rejected before writing.
    evil_buf = io.BytesIO()
    with zipfile.ZipFile(evil_buf, "w") as zf:
        zf.writestr("../../evil_diff.png", diff_png)
    with pytest.raises(TextureLibraryError, match="unsafe archive member"):
        download_ambientcg_set(
            "Evil001",
            tmp_path / "acg_evil",
            explicit_download=True,
            fetcher=lambda _url: evil_buf.getvalue(),
        )


# --------------------------------------------------------------------------- 5. Searchable index & zero-match rule


def test_index_search_filters_bilingual_ru_en_and_returns_empty_on_zero_match(tmp_path: Path) -> None:
    """F23 #5 + Acceptance: bilingual RU/EN search + filters; zero-match returns [] instead of random fallback."""
    oak = import_polyhaven_dir(REPO_OAK_DIR, metadata={"tile_size_m": [0.6, 0.6]})

    slate_dir = _make_synthetic_set(tmp_path, "dark_slate_stone", base_rgb=(42, 44, 48))
    slate = import_ambientcg_dir(
        slate_dir,
        set_id="dark_slate_stone",
        metadata={"tile_size_m": [1.2, 1.2], "license": "CC-BY-4.0", "author": "Studio"},
    )

    steel_dir = _make_synthetic_set(
        tmp_path, "brushed_steel", base_rgb=(175, 185, 200), normal_suffix="nor_dx", include_orm=True,
    )
    steel = import_texture_dir(
        steel_dir,
        set_id="brushed_steel",
        metadata={"tile_size_m": [0.25, 0.25], "license": "PROPRIETARY", "author": "Vendor"},
    )

    idx = TextureIndex()
    for s in (oak, slate, steel):
        idx.add(s)

    # RU & EN queries find oak_veneer_01 cleanly.
    ru_hits = idx.search("дуб")
    en_hits = idx.search("oak")
    assert ru_hits and ru_hits[0].texture_set.id == "oak_veneer_01"
    assert en_hits and en_hits[0].texture_set.id == "oak_veneer_01"

    # Structured filters narrow accurately.
    filtered = idx.search(
        category="wood",
        tone="warm",
        direction="horizontal",
        tile_scale_range_m=(0.4, 0.8),
        min_resolution=2048,
        license_filter="CC0-1.0",
    )
    assert [h.texture_set.id for h in filtered] == ["oak_veneer_01"]

    # Zero-match MUST return empty list — never substitute a random surface!
    assert idx.search("neon_alien_slime_999") == []
    assert idx.search("дуб", category="metal") == []
    assert idx.search("камень", min_resolution=4096) == []

    # Save / load index round-trip.
    saved = idx.save(tmp_path / "index.json")
    reloaded = TextureIndex.load(saved)
    assert len(reloaded) == 3
    assert reloaded.get("oak_veneer_01", verify_files=True).id == "oak_veneer_01"


# --------------------------------------------------------------------------- 6. Safe LLM selection (IDs only!)


def test_llm_shortlist_hides_paths_and_selection_rejects_arbitrary_local_paths(tmp_path: Path) -> None:
    """F23 #6: LLM receives only compact IDs/samples (no paths) and cannot inject local filesystem paths."""
    oak = import_polyhaven_dir(REPO_OAK_DIR)
    idx = TextureIndex([oak])
    hits = idx.search("oak")
    shortlist = build_llm_texture_shortlist(hits, limit=3)

    dumped = json.dumps(shortlist, ensure_ascii=False)
    assert "oak_veneer_01" in dumped
    assert str(REPO_OAK_DIR) not in dumped
    assert "root_dir" not in dumped
    assert ".jpg" not in dumped

    allowed_ids = [item["id"] for item in shortlist]
    schema = texture_selection_schema(allowed_ids)
    assert schema["properties"]["texture_set_id"]["enum"] == ["oak_veneer_01"]

    choice = parse_texture_selection(
        {
            "texture_set_id": "oak_veneer_01",
            "tint_color": "#e0c8a8",
            "scale_multiplier": 1.25,
            "rotation_deg": 90.0,
            "normal_strength": 0.85,
            "roughness_offset": -0.1,
        },
        allowed_ids=allowed_ids,
    )
    assert choice.texture_set_id == "oak_veneer_01"
    assert choice.tint_color == "#e0c8a8"

    # Reject unknown IDs and ANY filesystem path attempt.
    for bad_id in (
        "/etc/passwd",
        "../oak_veneer_01",
        "oak_veneer_01/oak_veneer_01_diff_2k.jpg",
        r"C:\textures\oak.jpg",
        "unlisted_wood_99",
    ):
        with pytest.raises(TextureLibraryError):
            parse_texture_selection({"texture_set_id": bad_id}, allowed_ids=allowed_ids)


# ---------------------------------------------------------- 7. Downscaled cache & selective invalidation


def test_downscaled_cache_and_selective_invalidation_on_change_or_delete(tmp_path: Path) -> None:
    """F23 #7 + Acceptance: cache verifies hashes; editing/deleting one set invalidates ONLY dependent shaders."""
    lib_dir = tmp_path / "lib"
    set_a_dir = _make_synthetic_set(lib_dir, "oak_a", base_rgb=(160, 110, 70), size=(256, 256))
    set_b_dir = _make_synthetic_set(lib_dir, "stone_b", base_rgb=(110, 112, 115), size=(256, 256))

    set_a = import_texture_dir(set_a_dir, metadata={"license": "CC0-1.0"})
    set_b = import_texture_dir(set_b_dir, metadata={"license": "CC0-1.0"})
    idx = TextureIndex([set_a, set_b])
    cache = TextureCache(tmp_path / "cache")

    # Build verified 64px downscales for both sets.
    a_small = cache.get_or_build(set_a, "base_color", max_side=64)
    b_small = cache.get_or_build(set_b, "base_color", max_side=64)
    assert a_small.is_file() and b_small.is_file()
    with Image.open(a_small) as img:
        assert max(img.size) == 64

    # Modify ONLY set_a's base_color on disk -> unrefreshed cache refuses stale digest.
    _write_rgb_png(set_a_dir / "oak_a_diff_1k.png", (256, 256), (90, 60, 40), gradient=True)
    with pytest.raises(TextureLibraryError, match="changed on disk"):
        cache.get_or_build(set_a, "base_color", max_side=64)

    deps = {"mat_table_top": ["oak_a"], "mat_plinth": ["stone_b"], "mat_combo": ["oak_a", "stone_b"]}
    report = idx.refresh(shader_dependencies=deps, cache=cache)
    assert report.changed_sets == ("oak_a",)
    assert report.deleted_sets == ()
    assert report.invalidated_shaders == ("mat_combo", "mat_table_top")
    assert report.untouched_shaders == ("mat_plinth",)
    assert report.purged_cache_files == 1
    assert not a_small.exists()
    assert b_small.is_file()  # Unrelated set cache stays warm!

    # Delete set_b on disk -> get(..., verify_files=True) raises loudly (NEVER silently substitutes!).
    shutil.rmtree(set_b_dir)
    with pytest.raises(TextureLibraryError, match="deleted or moved"):
        idx.get("stone_b", verify_files=True)
    del_report = idx.refresh(shader_dependencies=deps, cache=cache)
    assert del_report.deleted_sets == ("stone_b",)
    assert set(del_report.invalidated_shaders) == {"mat_combo", "mat_plinth"}
    assert del_report.untouched_shaders == ("mat_table_top",)


# --------------------------------------------------------------------------- 8. Portable bundle & redistribution gate


def test_portable_bundle_blocks_non_redistributable_before_publishing(tmp_path: Path) -> None:
    """F23 #8: report license/provenance blockers BEFORE writing any incomplete bundle."""
    unproven_dir = _make_synthetic_set(tmp_path / "src", "unproven_oak")
    unproven = import_texture_dir(unproven_dir)  # No license provenance!

    prop_dir = _make_synthetic_set(tmp_path / "src", "paid_leather")
    proprietary = import_texture_dir(prop_dir, metadata={"license": "PROPRIETARY", "author": "PaidLib"})

    out_dir = tmp_path / "should_not_publish"
    with pytest.raises(RedistributionBlockedError) as exc_info:
        package_portable_bundle(out_dir, [unproven, proprietary])

    blocked_ids = {item["id"] for item in exc_info.value.blocked}
    assert blocked_ids == {"unproven_oak", "paid_leather"}
    assert not (out_dir / "texture_manifest.json").exists()


def test_portable_bundle_reproduces_offline_after_relocation_and_catches_deletion(tmp_path: Path) -> None:
    """F23 Acceptance: package -> relocate -> delete originals -> offline verify & compile match byte-for-byte."""
    src_copy = tmp_path / "machine_a_lib" / "oak_veneer_01"
    shutil.copytree(REPO_OAK_DIR, src_copy)
    oak = import_polyhaven_dir(src_copy, metadata={"tile_size_m": [0.5, 0.5]})
    choice = TextureSelection(texture_set_id=oak.id, tint_color="#e5d0b8", scale_multiplier=0.8, rotation_deg=30.0)
    graph_a = compile_texture_set_material(oak, choice)

    bundle_a = tmp_path / "machine_a_bundle"
    manifest = package_portable_bundle(
        bundle_a,
        [oak],
        target_resolution=256,
        materials={graph_a.id: graph_a.to_dict()},
    )
    assert manifest.self_contained is True
    assert (bundle_a / "texture_manifest.json").is_file()

    # Relocate bundle to "another machine" and DELETE both original source and original bundle!
    relocated = tmp_path / "machine_b_offline" / "bundle"
    shutil.copytree(bundle_a, relocated)
    shutil.rmtree(src_copy)
    shutil.rmtree(bundle_a)

    reloaded_idx, reloaded_mats = load_portable_bundle(relocated)
    reloaded_oak = reloaded_idx.get("oak_veneer_01", verify_files=True)
    assert reloaded_oak.max_resolution == 256
    assert reloaded_oak.license.spdx == "CC0-1.0"
    paths = resolve_texture_paths(reloaded_oak)
    assert all(Path(p).is_file() for p in paths.values())
    assert parse_material_graph(reloaded_mats[graph_a.id]).digest() == graph_a.digest()

    # Corrupting or deleting one bundled map fails loudly instead of silently substituting!
    first_map = Path(next(iter(paths.values())))
    first_map.unlink()
    with pytest.raises(TextureLibraryError, match="deleted or moved"):
        load_portable_bundle(relocated)


# ---------------------------------------------------------- 9. MaterialGraph compilation (DX/Gloss/ORM)


def test_compile_texture_set_material_handles_glossiness_directx_orm_and_coatings(tmp_path: Path) -> None:
    """Compile DirectX normal + glossiness + packed ORM + F22 varnish into a valid MaterialGraph."""
    d = _make_synthetic_set(
        tmp_path,
        "aged_brass",
        base_rgb=(185, 145, 70),
        normal_suffix="nor_dx",
        use_glossiness=True,
        include_orm=True,
    )
    tset = import_texture_dir(d, metadata={"license": "CC0-1.0", "tile_size_m": [0.4, 0.4]})
    sel = TextureSelection(
        texture_set_id="aged_brass",
        tint_color="#f0d8a0",
        scale_multiplier=1.5,
        rotation_deg=45.0,
        normal_strength=0.9,
        roughness_offset=0.05,
    )
    varnish_v1 = CoatingLayer(id="clearcoat", kind="varnish", roughness=0.15, coat_weight=0.8)
    varnish_v2 = CoatingLayer(id="clearcoat", kind="varnish", roughness=0.35, coat_weight=0.8)

    g1 = compile_texture_set_material(tset, sel, coatings=(varnish_v1,), require_visible_pattern=True)
    g2 = compile_texture_set_material(tset, sel, coatings=(varnish_v2,), require_visible_pattern=True)

    validate_material_graph(g1)
    audit = validate_physical_consistency(g1)
    assert audit.passed, audit.violations

    by_id = {n.id: n for n in g1.nodes}
    assert "tex_gloss_invert" in by_id and by_id["tex_gloss_invert"].params["operation"] == "SUBTRACT"
    assert by_id["tex_normal"].params["normal_convention"] == "directx"
    assert by_id["tex_orm"].params["image_id"] == texture_image_id("aged_brass", "orm")
    assert any(lnk.from_node == "tex_orm" and lnk.from_socket == "B" for lnk in g1.links)
    assert any(lnk.from_node == "tex_orm" and lnk.from_socket == "R" for lnk in g1.links)
    # Updating varnish never alters the texture_set digest!
    assert g1.layer_digests["texture_set"] == g2.layer_digests["texture_set"]
    assert g1.layer_digests["coating:clearcoat"] != g2.layer_digests["coating:clearcoat"]

    # Mismatched selection ID must be rejected (no silent substitution).
    with pytest.raises(MaterialGraphError, match="does not match"):
        compile_texture_set_material(tset, TextureSelection(texture_set_id="other_set"))


def test_blender_profile_validates_texture_paths_safely(tmp_path: Path) -> None:
    profile = AssemblyProfile(root=tmp_path.resolve())
    base_mesh: dict[str, Any] = {
        "name": "panel",
        "vertices": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        "faces": [[0, 1, 2, 3]],
    }
    ok_mesh = {**base_mesh, "texture_paths": {"tex_oak:base_color": str(tmp_path / "diff.png")}}
    assert validate_request("add_custom_mesh", ok_mesh, assembly=profile) == 2

    bad_rel = {**base_mesh, "texture_paths": {"tex_oak:base_color": "relative/diff.png"}}
    with pytest.raises(ProfileError, match="absolute path"):
        validate_request("add_custom_mesh", bad_rel, assembly=profile)

    bad_trav = {**base_mesh, "texture_paths": {"tex_oak:base_color": str(tmp_path / ".." / "diff.png")}}
    with pytest.raises(ProfileError, match="parent"):
        validate_request("add_custom_mesh", bad_trav, assembly=profile)


# --------------------------------------------------------------------------- 10. CLI commands


def test_cli_texture_import_list_info_search_and_bundle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    catalog = tmp_path / "textures.json"

    assert cli_main([
        "texture", "import", str(REPO_OAK_DIR),
        "--provider", "polyhaven", "--catalog", str(catalog), "--tile", "0.5", "0.5", "--json",
    ]) == 0
    imported = json.loads(capsys.readouterr().out)
    assert imported["id"] == "oak_veneer_01"

    assert cli_main(["texture", "list", "--catalog", str(catalog), "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert [entry["id"] for entry in listed] == ["oak_veneer_01"]

    assert cli_main(["texture", "info", "oak_veneer_01", "--catalog", str(catalog), "--verify", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["normal_convention"] == "opengl"

    assert cli_main(["texture", "search", "дуб", "--catalog", str(catalog), "--json"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert [hit["id"] for hit in found] == ["oak_veneer_01"]

    # Zero-match search returns empty JSON array.
    assert cli_main(["texture", "search", "nonexistent_material_xyz", "--catalog", str(catalog), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []

    # Bundle export succeeds for CC0-1.0 oak set.
    bundle_dir = tmp_path / "cli_bundle"
    assert cli_main([
        "texture", "bundle", str(bundle_dir), "oak_veneer_01",
        "--catalog", str(catalog), "--resolution", "128", "--json",
    ]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["self_contained"] is True
    assert (bundle_dir / "texture_manifest.json").is_file()

    # Unproven local set is blocked at bundle time with exit code 1.
    unproven = _make_synthetic_set(tmp_path / "raw", "mystery_wood")
    assert cli_main(["texture", "import", str(unproven), "--catalog", str(catalog)]) == 0
    capsys.readouterr()
    assert (
        cli_main(["texture", "bundle", str(tmp_path / "blocked_bundle"), "mystery_wood", "--catalog", str(catalog)])
        == 1
    )
    assert "blocked by redistribution/license checks" in capsys.readouterr().err

"""Sample tabletop and floor appearance at the original camera resolution."""
import hashlib
import json
import sqlite3
import zlib
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .background_recolor import LUMINANCE, _feather_weights
from .recolor_config import (
    _named_config, _validate_color, palette_colors, resolve_floor_textures, resolve_table_textures, resolve_training_palettes,
)

TABLE_APPEARANCES = (
    "original",
    "color",
    "texture",
    "empty_table_mask",
    "floor_texture",
    "table_floor_texture",
    "table_color_floor_texture",
    "target_white_default_floor",
)
CACHE_VERSION = 1


def table_cache_path(directory, dataset):
    name = hashlib.sha256(str(dataset).encode()).hexdigest()[:24]
    return Path(directory) / f"{name}.sqlite3"


_databases = OrderedDict()


def _database(path):
    cached = _databases.get(path)
    if cached is not None:
        _databases.move_to_end(path)
        return cached
    if len(_databases) == 32:
        _, oldest = _databases.popitem(last=False)
        oldest.close()
    connection = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    _databases[path] = connection
    return connection


@lru_cache(maxsize=16)
def _texture(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


@lru_cache(maxsize=16)
def _pixel_grid(width, height):
    y, x = np.indices((height, width), dtype=np.float32)
    return x, y


def _texture_coordinates(matrix, size, placement):
    width, height = size
    x, y = _pixel_grid(width, height)
    denominator = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
    near_zero = np.abs(denominator) < 1e-5
    denominator[near_zero] = np.copysign(1e-5, denominator[near_zero])
    u = (matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]) / denominator
    v = (matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]) / denominator
    angle, scale, offset_u, offset_v = placement
    sine, cosine = np.sin(angle), np.cos(angle)
    return ((cosine * u - sine * v) * scale + offset_u,
            (sine * u + cosine * v) * scale + offset_v)


def _sample_texture(texture, u, v, *, offset=0):
    import cv2

    map_x = ((u % 1) * texture.shape[1] + offset).astype(np.float32)
    map_y = ((v % 1) * texture.shape[0] + offset).astype(np.float32)
    return cv2.remap(texture, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _repeating_texture(texture, matrix, size, placement):
    import cv2

    # Each rank already uses persistent worker processes.
    cv2.setNumThreads(1)
    return _sample_texture(texture, *_texture_coordinates(matrix, size, placement))


@lru_cache(maxsize=16)
def _texture_pyramid(path):
    import cv2

    levels = [_texture(path)]
    while max(levels[-1].shape[:2]) > 1:
        height, width = levels[-1].shape[:2]
        size = max(1, width // 2), max(1, height // 2)
        levels.append(cv2.resize(levels[-1], size, interpolation=cv2.INTER_AREA))
    return tuple(levels)


def _filtered_floor_texture(path, matrix, size, placement, mask):
    import cv2

    cv2.setNumThreads(1)
    levels = _texture_pyramid(path)
    height, width = levels[0].shape[:2]
    u, v = _texture_coordinates(matrix, size, placement)

    # Measure before wrapping so repeat seams do not inflate the footprint.
    y, x = np.nonzero(mask)
    y, x = y[::16], x[::16]
    h, w = mask.shape
    dx = np.where(x == w - 1, x - 1, x + 1)
    dy = np.where(y == h - 1, y - 1, y + 1)
    along_x = np.hypot((u[y, dx] - u[y, x]) * width, (v[y, dx] - v[y, x]) * height)
    along_y = np.hypot((u[dy, x] - u[y, x]) * width, (v[dy, x] - v[y, x]) * height)
    # A robust floor-wide footprint avoids abrupt changes from a few edge pixels.
    footprint = float(np.percentile(np.maximum(along_x, along_y), 80))
    lod = float(np.clip(np.log2(max(footprint, 1.0)) + 0.35, 0, len(levels) - 1))
    lower = int(lod)
    primary = _sample_texture(levels[lower], u, v, offset=-0.5)
    fraction = lod - lower
    if fraction == 0:
        return primary
    secondary = _sample_texture(levels[lower + 1], u, v, offset=-0.5)
    return cv2.addWeighted(primary, 1 - fraction, secondary, fraction, 0)


def _surface_cache(directory, manifest_hash, surface):
    path = Path(directory).resolve(strict=True)
    index = json.loads((path / "index.json").read_text())
    # The original tabletop cache predates the surface field.
    actual = (index["version"], index["manifest_sha256"], index.get("surface", "table"))
    if actual != (CACHE_VERSION, manifest_hash, surface):
        raise ValueError(f"The {surface} appearance cache does not match the training manifest or surface.")
    return path


def _surface_frame(cache, entry, row, size, surface):
    path = table_cache_path(cache, entry["dataset"])
    record = _database(path).execute(
        "SELECT mask, projection FROM frames WHERE episode = ? AND row = ?",
        (entry["episode_index"], row),
    ).fetchone()
    if record is None:
        raise ValueError(f"{surface.capitalize()} appearance cache lacks frame {row} for {entry['dataset']}.")
    packed, projection = record
    if packed is None:
        return None
    width, height = size
    decoded = np.frombuffer(zlib.decompress(packed), dtype=np.uint8)
    if len(decoded) != (width * height + 7) // 8:
        raise ValueError(f"{surface.capitalize()} mask dimensions do not match the video for {entry['dataset']}.")
    mask = np.unpackbits(decoded, count=width * height).reshape(height, width).astype(bool)
    return mask, projection


def _composite(output, mask, *, palette=None, texture=None):
    selected = output[mask].astype(np.float32)
    luma = (selected @ LUMINANCE)[:, None] / 255
    if palette is not None:
        dark, light = np.asarray(palette, dtype=np.float32)
        replacement = dark + luma * (light - dark)
    else:
        replacement = texture[mask] * np.clip(0.64 + 0.83 * luma, 0.72, 1.07)
    alpha = _feather_weights(mask)
    output[mask] = np.clip(np.rint(selected + alpha * (replacement - selected)), 0, 255).astype(np.uint8)


class TableAppearance:
    """An exclusive augmentation with legacy or unified table-color + floor color/texture modes."""

    def __init__(self, data, manifest, seed):
        config = data.table_appearance
        self.camera = data.get("head_camera", "front_head")
        if self.camera != "front_head":
            raise ValueError("Table appearance requires front_head.")
        self.floor_texture_prefilter = config.get("floor_texture_prefilter", True)
        if type(self.floor_texture_prefilter) is not bool:
            raise ValueError("floor_texture_prefilter must be a boolean.")
        self.random_placement = config.get("random_placement", False)
        if type(self.random_placement) is not bool:
            raise ValueError("random_placement must be a boolean.")
        self.min_table_area_fraction = float(config.get("min_table_area_fraction", 0.0))
        if not (0.0 <= self.min_table_area_fraction < 1.0):
            raise ValueError("min_table_area_fraction must be in [0, 1).")

        unified = config.get("unified_probability")
        self.unified_probability = None if unified is None else float(unified)
        self.seed = int(seed)
        manifest_hash = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
        self.cache = _surface_cache(config.cache_dir, manifest_hash, "table")
        self.floor_cache = None
        self.colors = ()
        self.floor_colors = ()
        self.textures = ()
        self.floor_textures = ()
        self.include_original_in_random = False
        self.target_table_default_floor_probability = 0.0
        self.target_table_colors = ()

        if self.unified_probability is not None:
            if not (0 < self.unified_probability <= 1):
                raise ValueError("unified_probability must be in (0, 1].")
            if float(config.get("color_probability", 0)) or float(config.get("texture_probability", 0)):
                raise ValueError("Do not combine unified_probability with color_probability/texture_probability.")
            if config.get("textures"):
                raise ValueError("Unified table-color + floor mode requires empty table_appearance.textures.")
            self.color_probability = 0.0
            self.texture_probability = 0.0
            self.total_probability = self.unified_probability

            palettes = resolve_training_palettes(data)
            paired = palette_colors(self.camera, palettes)
            extra = tuple(
                _validate_color(color, f"table_appearance.extra_colors.{name}")
                for name, color in config.get("extra_colors", {}).items()
            )
            self.colors = tuple(c[0] for c in paired) + tuple((c["dark_rgb"], c["light_rgb"]) for c in extra)
            self.floor_colors = tuple(c[1] for c in paired)
            floor_names = config.get("floor_textures")
            self.floor_textures = resolve_floor_textures(floor_names) if floor_names else ()
            if not config.get("floor_cache_dir"):
                raise ValueError("Unified mode requires table_appearance.floor_cache_dir.")
            self.floor_cache = _surface_cache(config.floor_cache_dir, manifest_hash, "floor")

            self.include_original_in_random = bool(config.get("include_original_in_random", False))
            self.target_table_default_floor_probability = float(
                config.get("target_table_default_floor_probability", 0.0)
            )
            if not (0.0 <= self.target_table_default_floor_probability <= self.unified_probability):
                raise ValueError(
                    "target_table_default_floor_probability must be in [0, unified_probability]."
                )
            self.target_table_colors = ()
            if self.target_table_default_floor_probability > 0:
                target_names = config.get("target_table_colors") or ()
                if not target_names:
                    raise ValueError(
                        "target_table_colors must be nonempty when target_table_default_floor_probability > 0."
                    )
                extra_map = {
                    name: _validate_color(color, f"table_appearance.extra_colors.{name}")
                    for name, color in config.get("extra_colors", {}).items()
                }
                resolved_targets = []
                for tname in target_names:
                    if tname in extra_map:
                        c = extra_map[tname]
                    else:
                        c = _validate_color(_named_config("table", tname), f"table.{tname}")
                    resolved_targets.append((tuple(c["dark_rgb"]), tuple(c["light_rgb"])))
                self.target_table_colors = tuple(resolved_targets)
        else:
            self.color_probability = float(config.color_probability)
            self.texture_probability = float(config.texture_probability)
            self.total_probability = self.color_probability + self.texture_probability
            if not (self.color_probability >= 0 and self.texture_probability >= 0
                    and 0 < self.total_probability <= 1):
                raise ValueError("Table appearance probabilities must be nonnegative and sum to (0, 1].")
            if self.color_probability:
                palettes = resolve_training_palettes(data)
                extra = tuple(
                    _validate_color(color, f"table_appearance.extra_colors.{name}")
                    for name, color in config.get("extra_colors", {}).items()
                )
                base = tuple(colors[0] for colors in palette_colors(self.camera, palettes))
                self.colors = base + tuple((color["dark_rgb"], color["light_rgb"]) for color in extra)
            table_names = config.get("textures") or ()
            if self.texture_probability and table_names:
                self.textures = resolve_table_textures(table_names)
            floor_names = config.get("floor_textures")
            self.floor_textures = resolve_floor_textures(floor_names) if floor_names else ()
            if self.texture_probability and not self.textures and not self.floor_textures:
                raise ValueError("table_appearance requires textures or floor_textures when texture_probability > 0.")
            if self.floor_textures:
                if not self.texture_probability or not config.get("floor_cache_dir"):
                    raise ValueError("Floor textures require texture_probability and table_appearance.floor_cache_dir.")
                self.floor_cache = _surface_cache(config.floor_cache_dir, manifest_hash, "floor")

    def _random_pose(self):
        return (
            float(np.random.uniform(-0.22, 0.22)),
            float(np.random.uniform(1.45, 2.35)),
            float(np.random.random()),
            float(np.random.random()),
        )

    def _placement(self, entry, surface="table"):
        textures = self.floor_textures if surface == "floor" else self.textures
        if self.random_placement:
            return textures[int(np.random.randint(len(textures)))], self._random_pose()
        # The frame order, DataLoader worker, and rank do not change the placement.
        key = f'{self.seed}\0{entry["dataset"]}\0{entry["episode_index"]}'.encode()
        if surface == "floor":
            key = b"floor\0" + key
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        return textures[int(rng.integers(len(textures)))], (rng.uniform(-0.22, 0.22), rng.uniform(1.45, 2.35),
                                      rng.random(), rng.random())

    def _valid_table(self, table):
        if table is None:
            return False
        if self.min_table_area_fraction > 0 and float(table[0].mean()) < self.min_table_area_fraction:
            return False
        return True

    def _choose(self, entry, row, size):
        draw = np.random.random()
        if draw >= self.total_probability:
            return {}, {}, "original"

        frames = {"table": _surface_frame(self.cache, entry, row, size, "table")}
        table_valid = self._valid_table(frames["table"])
        if self.unified_probability is not None:
            if draw < self.target_table_default_floor_probability:
                if not table_valid:
                    return {}, frames, "empty_table_mask"
                palette = self.target_table_colors[np.random.randint(len(self.target_table_colors))]
                return {"table": (palette, None)}, frames, "target_white_default_floor"

            n_colors = len(self.floor_colors)
            n_floor = n_colors + len(self.floor_textures)
            if self.include_original_in_random:
                table_choice = int(np.random.randint(1 + len(self.colors))) - 1
                floor_choice = int(np.random.randint(1 + n_floor)) - 1
            else:
                if not table_valid:
                    return {}, frames, "empty_table_mask"
                table_choice = int(np.random.randint(len(self.colors)))
                floor_choice = -1
                frames["floor"] = _surface_frame(self.floor_cache, entry, row, size, "floor")
                if frames["floor"] is not None:
                    floor_choice = int(np.random.randint(n_floor))

            if table_choice >= 0 and not table_valid:
                return {}, frames, "empty_table_mask"
            recipe = {}
            if table_choice >= 0:
                recipe["table"] = (self.colors[table_choice], None)
            if floor_choice >= 0:
                if "floor" not in frames:
                    frames["floor"] = _surface_frame(self.floor_cache, entry, row, size, "floor")
                if frames["floor"] is not None:
                    if floor_choice < n_colors:
                        recipe["floor"] = (self.floor_colors[floor_choice], None)
                    else:
                        asset = self.floor_textures[floor_choice - n_colors]
                        pose = self._random_pose() if self.random_placement else self._placement(entry, "floor")[1]
                        recipe["floor"] = (None, (asset, pose))
                        label = "table_color_floor_texture" if "table" in recipe else "floor_texture"
                        return recipe, frames, label
            return recipe, frames, "color" if recipe else "original"

        if draw < self.color_probability:
            if not table_valid:
                return {}, frames, "empty_table_mask"
            palette = self.colors[np.random.randint(len(self.colors))]
            return {"table": (palette, None)}, frames, "color"

        if self.floor_cache is not None:
            frames["floor"] = _surface_frame(self.floor_cache, entry, row, size, "floor")
        if not table_valid and (self.min_table_area_fraction > 0 or frames.get("floor") is None):
            return {}, frames, "empty_table_mask"
        recipe = {}
        if self.textures and table_valid:
            recipe["table"] = (None, self._placement(entry, "table"))
        if self.floor_textures and frames.get("floor") is not None:
            recipe["floor"] = (None, self._placement(entry, "floor"))
        if len(recipe) == 2:
            label = "table_floor_texture"
        elif "floor" in recipe:
            label = "floor_texture"
        else:
            label = "texture" if recipe else "empty_table_mask"
        return recipe, frames, label

    def _render(self, image, entry, row, recipe, frames):
        output = np.array(image.convert("RGB"))
        for surface, (palette, texture_recipe) in recipe.items():
            if surface in frames:
                frame = frames[surface]
            else:
                cache = self.floor_cache if surface == "floor" else self.cache
                frame = _surface_frame(cache, entry, row, image.size, surface)
            if frame is None:
                continue
            mask, projection = frame
            if texture_recipe is None:
                _composite(output, mask, palette=palette)
                continue
            asset, placement = texture_recipe
            matrix = np.frombuffer(projection, dtype="<f4").reshape(3, 3)
            if surface == "floor" and self.floor_texture_prefilter:
                texture = _filtered_floor_texture(asset, matrix, image.size, placement, mask)
            else:
                texture = _repeating_texture(_texture(asset), matrix, image.size, placement)
            _composite(output, mask, texture=texture)
        return Image.fromarray(output)

    def apply_sequence(self, images_with_rows, entry, anchor_row):
        """Use one anchor appearance and each selected frame's mask and projection."""
        anchor = next(image for row, image in images_with_rows if row == anchor_row)
        recipe, anchor_frames, appearance = self._choose(entry, anchor_row, anchor.size)
        if not recipe:
            return [image for _, image in images_with_rows], appearance
        return [
            self._render(image, entry, row, recipe, anchor_frames if row == anchor_row else {})
            for row, image in images_with_rows
        ], appearance

    def __call__(self, image, entry, row):
        images, appearance = self.apply_sequence([(row, image)], entry, row)
        return images[0], appearance

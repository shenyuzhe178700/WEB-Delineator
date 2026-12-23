# -*- coding: utf-8 -*-
"""生成海湾、河口、流域三要素的无重叠连续成果。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import fiona
import geopandas as gpd
from shapely import make_valid, union_all
from shapely.geometry import GeometryCollection
from shapely.ops import polygonize


ROOT = Path.cwd()
WORK_CRS = "EPSG:6933"
DEFAULT_BAY_DIR = ROOT / "data" / "bay"
DEFAULT_BASIN_DIR = ROOT / "data" / "watershed"
DEFAULT_ESTUARY_DIR = ROOT / "data" / "estuary"
DEFAULT_OUT_DIR = ROOT / "outputs" / "partition"

BAY_LAYERS = ("裁剪后_海湾范围", "海湾范围", "裁剪前_海湾范围", "bay_water_first_cut")
ESTUARY_LAYERS = ("estuary_range", "河口")
BASIN_LAYERS = ("流域范围",)
MOUTH_LAYERS = ("裁剪前_湾口线", "湾口线")
HEADLAND_LAYERS = ("裁剪前_岬角控制点", "岬角点")


def polygon_parts(geom):
    """Yield polygon pieces only, including pieces returned by make_valid."""
    if geom is None or geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        yield geom
    elif geom.geom_type in {"MultiPolygon", "GeometryCollection"}:
        for child in geom.geoms:
            yield from polygon_parts(child)


def clean_polygon(geoms):
    """Repair, discard non-area fragments, and dissolve polygon geometries."""
    parts = []
    for geom in geoms:
        if geom is None or geom.is_empty:
            continue
        parts.extend(part for part in polygon_parts(make_valid(geom)) if not part.is_empty)
    return union_all(parts) if parts else GeometryCollection()


def layer_name(path: Path, candidates: tuple[str, ...]) -> str | None:
    available = set(fiona.listlayers(path))
    return next((name for name in candidates if name in available), None)


def read_polygon(path: Path, candidates: tuple[str, ...]):
    layer = layer_name(path, candidates)
    if layer is None:
        raise ValueError(f"{path.name} 缺少图层：{' / '.join(candidates)}")
    gdf = gpd.read_file(path, layer=layer)
    if gdf.empty:
        raise ValueError(f"{path.name}:{layer} 为空")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return clean_polygon(gdf.to_crs(WORK_CRS).geometry), gdf.crs


def read_optional_layer(path: Path, candidates: tuple[str, ...], output_crs):
    layer = layer_name(path, candidates)
    if layer is None:
        return None
    gdf = gpd.read_file(path, layer=layer)
    if gdf.empty:
        return None
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf.to_crs(output_crs)


def resolve_bay_file(bay_dir: Path, bay_name: str) -> Path | None:
    exact = sorted(bay_dir.glob(f"CBBD-*_{bay_name}.gpkg"))
    if exact:
        return exact[0]
    return next(iter(sorted(bay_dir.glob(f"*_{bay_name}.gpkg"))), None)


def make_feature(geom, bay_name: str, output_crs, **attrs):
    values = {"bay_name": bay_name, **attrs}
    return gpd.GeoDataFrame([values], geometry=[geom], crs=WORK_CRS).to_crs(output_crs)


def gap_candidates(layers: dict[str, object], max_gap_m2: float):
    """Return bounded empty polygon cells and the layers whose boundaries touch them."""
    boundaries = [geom.boundary for geom in layers.values() if geom is not None and not geom.is_empty]
    occupied = clean_polygon(layers.values())
    for cell in polygonize(union_all(boundaries)):
        cell = clean_polygon([cell])
        if cell.is_empty or cell.area > max_gap_m2:
            continue
        if cell.intersection(occupied).area > 1.0:
            continue
        touched = [
            name for name, geom in layers.items()
            if not geom.is_empty and cell.boundary.intersection(geom.boundary).length > 0.01
        ]
        if touched:
            yield cell, set(touched)


def classify_gap(touched: set[str]) -> tuple[str | None, str]:
    """Apply the agreed rules. None means retain as an intentional blank."""
    if touched == {"海湾范围"}:
        return None, "海湾自身孔洞_保留"
    if touched == {"河口"}:
        return None, "河口自身孔洞_保留"
    if touched == {"流域范围"}:
        return "流域范围", "流域自身孔洞"
    if "河口" in touched and "流域范围" in touched and "海湾范围" not in touched:
        return "流域范围", "河口_流域缝隙"
    if "海湾范围" in touched:
        return "海湾范围", "含海湾的共享缝隙"
    if "河口" in touched:
        return "河口", "河口_其他共享缝隙"
    return "流域范围", "流域兜底"


def process_one(bay_name: str, args) -> dict:
    row = {"海湾": bay_name, "状态": "", "填充空隙数": 0, "保留空隙数": 0, "输出": ""}
    bay_file = resolve_bay_file(args.bay_dir, bay_name)
    basin_file = args.basin_dir / f"{bay_name}.gpkg"
    estuary_file = args.estuary_dir / f"{bay_name}.gpkg"
    if bay_file is None or not basin_file.exists() or not estuary_file.exists():
        missing = []
        if bay_file is None:
            missing.append("海湾")
        if not basin_file.exists():
            missing.append("流域")
        if not estuary_file.exists():
            missing.append("河口")
        row["状态"] = "缺少输入：" + "、".join(missing)
        return row

    try:
        bay_raw, output_crs = read_polygon(bay_file, BAY_LAYERS)
        basin_raw, _ = read_polygon(basin_file, BASIN_LAYERS)
        estuary_raw, _ = read_polygon(estuary_file, ESTUARY_LAYERS)

        # 河口是独立的权威对象，但只保留当前海湾—流域工作区内的部分。
        work_area = clean_polygon([bay_raw, basin_raw])
        estuary = clean_polygon([estuary_raw.intersection(work_area)])
        bay = clean_polygon([bay_raw.difference(estuary)])
        basin = clean_polygon([basin_raw.difference(estuary).difference(bay)])
        layers = {"海湾范围": bay, "河口": estuary, "流域范围": basin}

        filled_records, retained_records = [], []
        additions = {name: [] for name in layers}
        for gap, touched in gap_candidates(layers, args.max_gap_km2 * 1_000_000):
            target, gap_kind = classify_gap(touched)
            record = {
                "bay_name": bay_name,
                "gap_kind": gap_kind,
                "touches": "、".join(sorted(touched)),
                "area_km2": round(gap.area / 1_000_000, 8),
                "geometry": gap,
            }
            if target is None:
                retained_records.append(record)
            else:
                record["assigned_to"] = target
                additions[target].append(gap)
                filled_records.append(record)

        for name, geoms in additions.items():
            if geoms:
                layers[name] = clean_polygon([layers[name], *geoms])

        # Reapply mutual exclusion after filling, retaining the agreed priority.
        estuary = clean_polygon([layers["河口"].difference(layers["海湾范围"])])
        basin = clean_polygon([
            layers["流域范围"].difference(layers["海湾范围"]).difference(estuary)
        ])
        bay = layers["海湾范围"]

        output = args.out_dir / bay_file.name
        if output.exists() and not args.force:
            row["状态"] = "跳过(已存在)"
            row["输出"] = str(output)
            return row
        args.out_dir.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.stem + ".tmp.gpkg")
        if temporary.exists():
            temporary.unlink()

        make_feature(bay, bay_name, output_crs, area_km2=round(bay.area / 1_000_000, 6)).to_file(temporary, layer="海湾范围", driver="GPKG")
        make_feature(estuary, bay_name, output_crs, area_km2=round(estuary.area / 1_000_000, 6)).to_file(temporary, layer="河口", driver="GPKG", mode="a")
        make_feature(basin, bay_name, output_crs, area_km2=round(basin.area / 1_000_000, 6)).to_file(temporary, layer="流域范围", driver="GPKG", mode="a")
        make_feature(bay.boundary, bay_name, output_crs).to_file(temporary, layer="海湾范围边界", driver="GPKG", mode="a")

        river = read_optional_layer(basin_file, ("河网",), output_crs)
        if river is not None:
            river.to_file(temporary, layer="河网", driver="GPKG", mode="a")
        for candidates, output_layer in ((MOUTH_LAYERS, "湾口线"), (HEADLAND_LAYERS, "岬角点")):
            auxiliary = read_optional_layer(bay_file, candidates, output_crs)
            if auxiliary is not None:
                auxiliary.to_file(temporary, layer=output_layer, driver="GPKG", mode="a")

        if filled_records:
            gpd.GeoDataFrame(filled_records, crs=WORK_CRS).to_crs(output_crs).to_file(temporary, layer="空间连续_填充空隙", driver="GPKG", mode="a")
        if retained_records:
            gpd.GeoDataFrame(retained_records, crs=WORK_CRS).to_crs(output_crs).to_file(temporary, layer="空间连续_保留空隙", driver="GPKG", mode="a")

        temporary.replace(output)
        row.update({
            "状态": "完成",
            "填充空隙数": len(filled_records),
            "保留空隙数": len(retained_records),
            "输出": str(output),
        })
    except Exception as exc:
        row["状态"] = f"失败：{exc}"
    return row


def main():
    parser = argparse.ArgumentParser(description="海湾—河口—流域三要素空间连续性")
    parser.add_argument("bays", nargs="+", help="海湾名称，例如：三沙湾 碣石湾")
    parser.add_argument("--bay-dir", type=Path, default=DEFAULT_BAY_DIR)
    parser.add_argument("--basin-dir", type=Path, default=DEFAULT_BASIN_DIR)
    parser.add_argument("--estuary-dir", type=Path, default=DEFAULT_ESTUARY_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-gap-km2", type=float, default=5.0, help="可填封闭空隙的面积上限，默认 5 km²")
    parser.add_argument("--force", action="store_true", help="覆盖已有输出")
    args = parser.parse_args()

    rows = []
    for index, bay_name in enumerate(args.bays, start=1):
        row = process_one(bay_name, args)
        rows.append(row)
        print(f"[{index}/{len(args.bays)}] {bay_name}：{row['状态']}，填充 {row['填充空隙数']}，保留 {row['保留空隙数']}")

    if rows:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        report = args.out_dir / "_三要素空间连续性汇总.csv"
        with report.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"汇总：{report}")


if __name__ == "__main__":
    main()

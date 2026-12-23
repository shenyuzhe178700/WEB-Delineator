"""将列表或手动 WGS84 坐标转换为经过校验的下载多边形。"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

from shapely.geometry import Polygon, box, mapping
from shapely.validation import explain_validity


def region_from_polygon(name: str, coordinates) -> dict:
    if isinstance(coordinates, str):
        coordinates = json.loads(coordinates)
    if not isinstance(coordinates, (list, tuple)) or len(coordinates) < 3:
        raise ValueError("多边形至少需要 3 个按边界顺序排列的经纬度顶点")
    points = []
    for point in coordinates:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("顶点格式必须是 [经度, 纬度]")
        lon, lat = map(float, point)
        if not math.isfinite(lon) or not math.isfinite(lat):
            raise ValueError("坐标必须是有限数字")
        if not -180 <= lon <= 180 or not -90 < lat < 90:
            raise ValueError("经度范围为 [-180,180]，纬度须在 (-90,90) 内")
        points.append((lon, lat))
    polygon = Polygon(points)
    if not polygon.is_valid or polygon.is_empty or polygon.area <= 0:
        raise ValueError(f"多边形无效：{explain_validity(polygon)}")
    if polygon.bounds[2] - polygon.bounds[0] > 180:
        raise ValueError("不支持跨越日期变更线或经度跨度大于 180° 的范围，请拆分区域")
    name = str(name).strip()
    safe = re.sub(r'[\\/:*?"<>|\s]+', '_', name).strip(' ._')
    if not safe or safe.upper().split('.')[0] in {
        'CON', 'PRN', 'AUX', 'NUL',
        *[f'COM{i}' for i in range(1, 10)], *[f'LPT{i}' for i in range(1, 10)],
    }:
        raise ValueError("区域名称为空或不能作为文件名")
    return {"name": name, "safe_name": safe, "bbox": list(polygon.bounds),
            "geometry": mapping(polygon)}


def region_from_bbox(name: str, bounds) -> dict:
    if isinstance(bounds, str):
        bounds = re.split(r'[,，\s]+', bounds.strip())
    if len(bounds) != 4:
        raise ValueError("范围必须有 4 个数：最小经度,最小纬度,最大经度,最大纬度")
    xmin, ymin, xmax, ymax = map(float, bounds)
    if not all(map(math.isfinite, (xmin, ymin, xmax, ymax))) or xmin >= xmax or ymin >= ymax:
        raise ValueError("范围无效：最小经纬度必须小于最大经纬度，不自动交换坐标顺序")
    return region_from_polygon(name, list(box(xmin, ymin, xmax, ymax).exterior.coords))


def _angle(text: str) -> float:
    text = text.strip().upper().replace('º', '°')
    match = re.fullmatch(
        r'([+-]?\d+(?:\.\d+)?)\s*(?:°\s*(?:(\d+(?:\.\d+)?)\s*[′\']\s*'
        r'(?:(\d+(?:\.\d+)?)\s*[″"])?)?)?\s*([NSEW])?', text)
    if not match:
        raise ValueError(f"无法解析坐标：{text}；使用十进制度或 24°30′00″N")
    degree, minute, second, hemisphere = match.groups()
    minute, second = float(minute or 0), float(second or 0)
    if minute >= 60 or second >= 60:
        raise ValueError("分和秒必须小于 60")
    value = abs(float(degree)) + minute / 60 + second / 3600
    negative = degree.startswith('-') or hemisphere in ('S', 'W')
    return -value if negative else value


def _angle_range(text: str):
    parts = re.split(r'\s*(?:~|～|至|–|—)\s*', text.strip())
    if len(parts) != 2:
        raise ValueError("TXT 范围用 ~ 分隔两个坐标，例如 24.1~24.8")
    return sorted(_angle(part) for part in parts)


def load_regions(path: str | Path) -> list[dict]:
    source = Path(path)
    regions = []
    with source.open(encoding='utf-8-sig', newline='') as handle:
        if source.suffix.lower() == '.csv':
            reader = csv.DictReader(handle)
            for line_no, row in enumerate(reader, 2):
                try:
                    name = row.get('name') or row.get('海湾名称') or ''
                    if row.get('polygon', '').strip():
                        region = region_from_polygon(name, row['polygon'])
                    else:
                        region = region_from_bbox(name, [row[key] for key in
                            ('min_lon', 'min_lat', 'max_lon', 'max_lat')])
                    regions.append(region)
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(f"{source.name} 第 {line_no} 行：{error}") from error
        else:
            for line_no, line in enumerate(handle, 1):
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = [part.strip() for part in line.strip('|').split('|')]
                if parts[0] in ('海湾名称', '海湾', '名称', 'name') or set(line) <= set('|-: '):
                    continue
                try:
                    if len(parts) >= 5:
                        region = region_from_bbox(parts[0], parts[1:5])
                    elif len(parts) >= 3:
                        # 旧表格约定：名称 | 纬度范围 | 经度范围 | 可选说明
                        ymin, ymax = _angle_range(parts[1])
                        xmin, xmax = _angle_range(parts[2])
                        region = region_from_bbox(parts[0], [xmin, ymin, xmax, ymax])
                    else:
                        raise ValueError("需提供 名称|最小经度|最小纬度|最大经度|最大纬度")
                    regions.append(region)
                except (ValueError, TypeError) as error:
                    raise ValueError(f"{source.name} 第 {line_no} 行：{error}") from error
    if not regions:
        raise ValueError("坐标列表为空")
    keys = [region['safe_name'].casefold() for region in regions]
    if len(keys) != len(set(keys)):
        raise ValueError("区域名称重复或文件名冲突，请使用不同名称")
    return regions


def write_regions(path: str | Path, regions: list[dict]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": item['name']},
         "geometry": item['geometry']} for item in regions]}
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

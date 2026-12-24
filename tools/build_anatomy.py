"""Build the bundled, reduced anatomy meshes from the credited source GLBs.

Requires numpy. Source files live in data/anatomy_source (see anatomy/CREDITS.md).
The output format is two uint32 counts, 10 float32 values per vertex, then
uint32 triangle indices. Coordinates are in meters, Y up, +Z anterior.
"""
import argparse
import json
import re
import struct
from pathlib import Path

import numpy as np


TYPES = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
SIZES = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


class Glb:
    def __init__(self, path):
        data = Path(path).read_bytes()
        magic, version, _ = struct.unpack_from('<4sII', data)
        if magic != b'glTF' or version != 2:
            raise ValueError(f'Invalid GLB: {path}')
        size, kind = struct.unpack_from('<II', data, 12)
        if kind != 0x4e4f534a:
            raise ValueError('Missing JSON chunk')
        self.j = json.loads(data[20:20 + size])
        binary_size, binary_kind = struct.unpack_from('<II', data, 20 + size)
        if binary_kind != 0x004e4942:
            raise ValueError('Missing BIN chunk')
        self.binary = memoryview(data)[28 + size:28 + size + binary_size]

    def array(self, index):
        a = self.j['accessors'][index]
        v = self.j['bufferViews'][a['bufferView']]
        dtype = np.dtype(TYPES[a['componentType']])
        size = SIZES[a['type']]
        stride = v.get('byteStride', size * dtype.itemsize)
        result = np.ndarray((a['count'], size), dtype=dtype, buffer=self.binary,
                            offset=v.get('byteOffset', 0) + a.get('byteOffset', 0),
                            strides=(stride, dtype.itemsize)).copy()
        if a.get('normalized') and dtype.kind in 'iu':
            info = np.iinfo(dtype)
            result = np.maximum(result.astype(np.float32) / info.max, -1)
        return result

    def primitives(self, node):
        mesh = self.j['meshes'][node['mesh']]
        for p in mesh['primitives']:
            if p.get('mode', 4) != 4:
                continue
            attrs = p['attributes']
            pos = self.array(attrs['POSITION']).astype(np.float32)
            ix = (self.array(p['indices']).reshape(-1) if 'indices' in p
                  else np.arange(len(pos))).astype(np.int32).reshape(-1, 3)
            norm = self.array(attrs['NORMAL']).astype(np.float32) if 'NORMAL' in attrs else None
            yield pos, ix, norm


def normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def normals(pos, ix):
    n = np.zeros_like(pos)
    face = np.cross(pos[ix[:, 1]] - pos[ix[:, 0]], pos[ix[:, 2]] - pos[ix[:, 0]])
    for k in range(3):
        np.add.at(n, ix[:, k], face)
    return normalize(n)


def cluster(pos, ix, norm, grid):
    # Preserve separate anatomical pieces. Small structures receive a finer grid.
    grid = min(grid, max(float(np.linalg.norm(np.ptp(pos, axis=0))) / 35, 0.0003))
    cells = np.floor((pos - pos.min(axis=0)) / grid).astype(np.int32)
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    count = np.bincount(inverse)
    out = np.zeros((len(count), 3), np.float32)
    n = np.zeros_like(out)
    np.add.at(out, inverse, pos)
    np.add.at(n, inverse, norm)
    out /= count[:, None]
    tri = inverse[ix]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    return out, tri.astype(np.int32), normalize(n), inverse, count


def segment(name, side, center, skeleton):
    x, y, _ = center
    name = name.lower()
    left = side == 'left' if side in ('left', 'right') else x >= 0
    base = 2 if left else 8
    if skeleton:
        if re.search(r'femur|patella', name):
            return base + 3
        if re.search(r'tibia|fibula', name):
            return base + 4
        if re.search(r'tarsal|calcane|talus|metatars|toe|cuboid|navicular|cuneiform', name):
            return base + 5 if y < .25 else 0
        if re.search(r'humerus', name):
            return base
        if re.search(r'radius|ulna', name):
            return base + 1
        if re.search(r'carpal|metacarp|finger|thumb|phalan|capitate|hamate|lunate|pisiform|scaphoid|trapezium|trapezoid|triquetr', name):
            return base + (5 if y < .25 else 2)
        return 1 if y > 1.50 else 0
    if y > 1.52:
        return 1
    if y < .94 and abs(x) < .22:
        return base + (5 if y < .12 else 4 if y < .49 else 3)
    if abs(x) > .205 and .68 < y < 1.48:
        return base + (2 if y < .87 else 1 if y < 1.13 else 0)
    return 0


def packed_piece(pos, ix, norm, color, bone, grid):
    if norm is None:
        norm = normals(pos, ix)
    pos, ix, norm, inverse, counts = cluster(pos, ix, normalize(norm), grid)
    if isinstance(color, np.ndarray):
        merged = np.zeros((len(counts),3),np.float32)
        np.add.at(merged,inverse,color)
        color = merged / counts[:,None]
    out = np.empty((len(pos), 10), dtype='<f4')
    out[:, :3], out[:, 3:6], out[:, 6:9], out[:, 9] = pos, norm, color, bone
    return out, ix


def write_group(path, pieces):
    vertices, indices, offset = [], [], 0
    for v, i in pieces:
        vertices.append(v)
        indices.append(i.astype(np.uint32).reshape(-1) + offset)
        offset += len(v)
    v = np.concatenate(vertices) if vertices else np.empty((0, 10), '<f4')
    i = np.concatenate(indices).astype('<u4') if indices else np.empty(0, '<u4')
    with path.open('wb') as f:
        f.write(struct.pack('<II', len(v), len(i)))
        f.write(v.tobytes())
        f.write(i.tobytes())
    print(path.name, len(v), 'vertices', len(i) // 3, 'triangles')


def build(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    model = Glb(source / 'ecorche.glb')
    groups = {'skeleton': [], 'deep': [], 'surface': [], 'organs': [], 'eyes': []}
    for node in model.j['nodes']:
        if 'mesh' not in node:
            continue
        meta = node['extras']
        layer = {'skeleton': 'skeleton', 'deep muscles': 'deep',
                 'superficial muscles': 'surface'}[meta['layer']]
        if meta.get('tissue') == 'eye':
            if 'sclera' not in meta['name'].lower():
                continue
            layer = 'eyes'
        for pos, ix, norm in model.primitives(node):
            primitive = model.j['meshes'][node['mesh']]['primitives'][0]
            attrs = primitive['attributes']
            pos *= .0001
            center = (pos.min(axis=0) + pos.max(axis=0)) / 2
            bone = segment(meta['name'], meta.get('side'), center, layer == 'skeleton')
            color = {'skeleton': (.87, .80, .66), 'deep': (.58, .19, .18),
                     'surface': (.77, .29, .24), 'eyes': (.91,.91,.84)}[layer]
            if layer in ('deep','surface') and 'COLOR_0' in attrs:
                # Preserve the source's baked tissue shading and lighter tendons.
                source_color=model.array(attrs['COLOR_0'])[:,:3].astype(np.float32)
                luminance=source_color @ np.array([.2126,.7152,.0722],np.float32)
                tone=np.clip((luminance / max(float(np.median(luminance)),1e-5))**.3,.76,1.2)
                pale=np.clip((source_color[:,1]/np.maximum(source_color[:,0],1e-5)-.25)/.55,0,.8)
                color=(np.array(color)[None,:]*tone[:,None]*(1-pale[:,None])
                       + np.array([.88,.73,.60])[None,:]*pale[:,None]).clip(0,1)
            groups[layer].append(packed_piece(pos, ix, norm, color, bone,
                                               .0025 if layer == 'skeleton' else .005))

    # Each organ is independently fitted to an approximate location in the
    # reference body. These placements are illustrative, not patient data.
    organs = [
        ('hra_brain.glb', (0, 1.625, -.005), (.15, .17, .17), (.83, .56, .54), 1),
        ('hra_heart.glb', (.035, 1.30, .045), (.105, .135, .11), (.73, .16, .20), 0),
        ('hra_liver.glb', (-.055, 1.20, .025), (.24, .14, .16), (.52, .22, .17), 0),
        ('hra_kidney_left.glb', (.065, 1.16, -.055), (.065, .11, .055), (.65, .24, .23), 0),
        ('hra_kidney_right.glb', (-.065, 1.14, -.055), (.065, .11, .055), (.65, .24, .23), 0),
        ('hra_VH_M_Lung.glb', (0, 1.32, .015), (.34, .27, .20), (.79, .43, .43), 0),
        ('hra_VH_M_Small_Intestine.glb', (0, 1.055, .015), (.22, .19, .15), (.83, .57, .43), 0),
        ('hra_SBU_M_Intestine_Large.glb', (0, 1.08, .015), (.26, .23, .16), (.72, .43, .32), 0),
        ('hra_VH_M_Pancreas.glb', (.01, 1.20, -.015), (.17, .055, .045), (.85, .65, .41), 0),
        ('hra_VH_M_Spleen.glb', (.12, 1.20, -.025), (.065, .12, .065), (.52, .23, .32), 0),
    ]
    included = []
    for filename, center, dims, color, bone in organs:
        path = source / filename
        if not path.exists():
            raise FileNotFoundError(f'{path}: run tools/fetch_anatomy.py first')
        glb = Glb(path)
        raw = [p for n in glb.j['nodes'] if 'mesh' in n for p in glb.primitives(n)]
        if not raw:
            continue
        lo = np.min([p[0].min(axis=0) for p in raw], axis=0)
        hi = np.max([p[0].max(axis=0) for p in raw], axis=0)
        scale = np.min(np.array(dims) / np.maximum(hi - lo, 1e-8))
        for pos, ix, norm in raw:
            pos = (pos - (lo + hi) / 2) * scale + center
            groups['organs'].append(packed_piece(pos, ix, norm, color, bone, .0035))
        included.append(filename)
    for group, pieces in groups.items():
        write_group(dest / (group + '.bin'), pieces)
    (dest / 'model.json').write_text(json.dumps({'version': 1, 'groups': list(groups),
        'organSources': included}, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=Path('data/anatomy_source'))
    parser.add_argument('--output', type=Path, default=Path('extension/anatomy'))
    args = parser.parse_args()
    build(args.source, args.output)

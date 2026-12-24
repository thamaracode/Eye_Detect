"""Fetch the credited source models used by build_anatomy.py."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data' / 'anatomy_source'
HRA = 'https://ccf-ontology.hubmapconsortium.org/objects/v1.2/'
FILES = {
    'ecorche.glb': 'https://raw.githubusercontent.com/Charleeh/ecorche/main/model/ecorche.glb',
    'hra_brain.glb': HRA + 'Allen_M_Brain.glb',
    'hra_heart.glb': HRA + 'VH_M_Heart.glb',
    'hra_liver.glb': HRA + 'VH_M_Liver.glb',
    'hra_kidney_left.glb': HRA + 'VH_M_Kidney_L.glb',
    'hra_kidney_right.glb': HRA + 'VH_M_Kidney_R.glb',
    'hra_VH_M_Lung.glb': HRA + 'VH_M_Lung.glb',
    'hra_VH_M_Small_Intestine.glb': HRA + 'VH_M_Small_Intestine.glb',
    'hra_SBU_M_Intestine_Large.glb': HRA + 'SBU_M_Intestine_Large.glb',
    'hra_VH_M_Pancreas.glb': HRA + 'VH_M_Pancreas.glb',
    'hra_VH_M_Spleen.glb': HRA + 'VH_M_Spleen.glb',
}


def fetch(item):
    name, url = item
    dest = SOURCE / name
    if dest.exists() and dest.read_bytes()[:4] == b'glTF':
        print(name, 'already present')
        return
    with urlopen(url, timeout=180) as response:
        data = response.read()
    if data[:4] != b'glTF':
        raise ValueError(f'Invalid GLB response for {name}')
    dest.write_bytes(data)
    print(name, len(data))


if __name__ == '__main__':
    SOURCE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, FILES.items()))

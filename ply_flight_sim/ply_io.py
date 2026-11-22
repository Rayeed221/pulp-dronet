"""
Minimal, dependency-free (numpy only) PLY reader / writer.

Supports ascii, binary_little_endian and binary_big_endian files, point
clouds and triangle/quad meshes.  Meshes are turned into point clouds by
sampling their surface (so the rest of the simulator only deals with points).
"""

from __future__ import annotations

import numpy as np

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def _parse_header(f):
    if f.readline().strip() != b"ply":
        raise ValueError("not a PLY file")
    fmt, elements = None, []
    while True:
        line = f.readline()
        if not line:
            raise ValueError("unexpected EOF in PLY header")
        tok = line.decode("ascii", "ignore").split()
        if not tok or tok[0] in ("comment", "obj_info"):
            continue
        if tok[0] == "format":
            fmt = tok[1]
        elif tok[0] == "element":
            elements.append({"name": tok[1], "count": int(tok[2]), "props": []})
        elif tok[0] == "property":
            if tok[1] == "list":
                elements[-1]["props"].append(("list", tok[4], tok[2], tok[3]))
            else:
                elements[-1]["props"].append(("scalar", tok[2], tok[1]))
        elif tok[0] == "end_header":
            break
    if fmt is None:
        raise ValueError("PLY header has no format line")
    return fmt, elements


def _read_ascii(f, elements):
    out = {}
    for el in elements:
        rows = []
        for _ in range(el["count"]):
            rows.append(f.readline().split())
        if all(p[0] == "scalar" for p in el["props"]):
            arr = np.array(rows, dtype=np.float64) if rows else np.zeros((0, len(el["props"])))
            out[el["name"]] = {p[1]: arr[:, i] for i, p in enumerate(el["props"])}
        else:  # list properties (faces): keep first list property only
            faces = []
            for r in rows:
                n = int(r[0])
                faces.append([int(x) for x in r[1:1 + n]])
            out[el["name"]] = {"faces": faces}
    return out


def _read_binary(f, elements, endian):
    out = {}
    for el in elements:
        n = el["count"]
        if all(p[0] == "scalar" for p in el["props"]):
            dt = np.dtype([(p[1], endian + _PLY_TYPES[p[2]]) for p in el["props"]])
            data = np.frombuffer(f.read(dt.itemsize * n), dtype=dt, count=n)
            out[el["name"]] = {name: data[name] for name in dt.names}
            continue
        lists = [p for p in el["props"] if p[0] == "list"]
        if len(el["props"]) == 1 and len(lists) == 1:
            _, name, ctype, itype = el["props"][0]
            cdt, idt = np.dtype(endian + _PLY_TYPES[ctype]), np.dtype(endian + _PLY_TYPES[itype])
            pos = f.tell()
            first = np.frombuffer(f.read(cdt.itemsize), dtype=cdt)
            f.seek(pos)
            k = int(first[0]) if first.size else 0
            fast = np.dtype([("n", cdt), ("i", idt, (k,))])
            raw = f.read(fast.itemsize * n)
            if len(raw) == fast.itemsize * n:  # try the uniform-polygon fast path
                arr = np.frombuffer(raw, dtype=fast, count=n)
                if np.all(arr["n"] == k):
                    out[el["name"]] = {"faces": arr["i"].astype(np.int64)}
                    continue
            f.seek(pos)
        # slow generic path (mixed polygon sizes / extra per-face props)
        faces = []
        for _ in range(n):
            for p in el["props"]:
                if p[0] == "scalar":
                    f.read(np.dtype(_PLY_TYPES[p[2]]).itemsize)
                else:
                    cdt = np.dtype(endian + _PLY_TYPES[p[2]])
                    idt = np.dtype(endian + _PLY_TYPES[p[3]])
                    cnt = int(np.frombuffer(f.read(cdt.itemsize), dtype=cdt)[0])
                    idx = np.frombuffer(f.read(idt.itemsize * cnt), dtype=idt)
                    if p is lists[0]:
                        faces.append(idx.tolist())
        out[el["name"]] = {"faces": faces}
    return out


def _sample_mesh(verts, vcols, faces, spacing, rng):
    """Uniformly sample points on triangles (quads/polygons are fan-triangulated)."""
    tris = []
    if isinstance(faces, np.ndarray):
        for i in range(1, faces.shape[1] - 1):
            tris.append(faces[:, [0, i, i + 1]])
    else:
        for f in faces:
            for i in range(1, len(f) - 1):
                tris.append(np.array([[f[0], f[i], f[i + 1]]]))
    if not tris:
        return verts, vcols
    tri = np.concatenate(tris, axis=0)
    a, b, c = verts[tri[:, 0]], verts[tri[:, 1]], verts[tri[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n_per = np.maximum(1, np.ceil(area / (spacing * spacing))).astype(np.int64)
    n_per = np.minimum(n_per, 20000)
    idx = np.repeat(np.arange(len(tri)), n_per)
    r1, r2 = rng.random(len(idx)), rng.random(len(idx))
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    r1, r2 = r1[:, None], r2[:, None]
    pts = a[idx] + r1 * (b[idx] - a[idx]) + r2 * (c[idx] - a[idx])
    cols = None
    if vcols is not None:
        ca, cb, cc = (vcols[tri[:, k]].astype(np.float32) for k in range(3))
        cols = (ca[idx] + r1 * (cb[idx] - ca[idx]) + r2 * (cc[idx] - ca[idx]))
    return (np.concatenate([verts, pts]),
            None if cols is None else np.concatenate([vcols.astype(np.float32), cols]))


def load_ply(path, mesh_spacing=0.03, seed=0):
    """
    Returns (points[N,3] float32, colors[N,3] uint8 or None).
    ``mesh_spacing`` is the surface sampling distance (in file units) used when
    the file contains faces.
    """
    with open(path, "rb") as f:
        fmt, elements = _parse_header(f)
        if fmt == "ascii":
            data = _read_ascii(f, elements)
        elif fmt == "binary_little_endian":
            data = _read_binary(f, elements, "<")
        elif fmt == "binary_big_endian":
            data = _read_binary(f, elements, ">")
        else:
            raise ValueError(f"unsupported PLY format: {fmt}")
    if "vertex" not in data:
        raise ValueError("PLY file has no vertex element")
    v = data["vertex"]
    pts = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    cols = None
    for names in (("red", "green", "blue"), ("r", "g", "b"),
                  ("diffuse_red", "diffuse_green", "diffuse_blue")):
        if all(n in v for n in names):
            cols = np.stack([v[n] for n in names], axis=1).astype(np.float32)
            if cols.max() <= 1.0:
                cols = cols * 255.0
            break
    face_el = data.get("face")
    if face_el is not None and len(face_el.get("faces", [])) > 0:
        pts, cols = _sample_mesh(pts, cols, face_el["faces"], mesh_spacing,
                                 np.random.default_rng(seed))
    ok = np.isfinite(pts).all(axis=1)
    pts = pts[ok]
    cols = None if cols is None else np.clip(cols[ok], 0, 255).astype(np.uint8)
    return pts.astype(np.float32), cols


def save_ply(path, pts, cols=None):
    """Write a binary little-endian point-cloud PLY."""
    pts = np.asarray(pts, dtype=np.float32)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if cols is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    arr = np.empty(len(pts), dtype=fields)
    arr["x"], arr["y"], arr["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    if cols is not None:
        arr["red"], arr["green"], arr["blue"] = cols[:, 0], cols[:, 1], cols[:, 2]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(pts)}",
              "property float x", "property float y", "property float z"]
    if cols is not None:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    header.append("end_header\n")
    with open(path, "wb") as f:
        f.write("\n".join(header).encode("ascii"))
        f.write(arr.tobytes())

"""3-D panels of a corner-point field for the compare, history-matching and placement pages (used by norne3d.py)."""
# SPDX-License-Identifier: Apache-2.0
import math
import os
import numpy as np
import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.lines import Line2D
pv = None
if os.environ.get("NVRS_USE_PYVISTA", "0") == "1":
    try:
        import pyvista as pv
        pv.OFF_SCREEN = True
    except Exception:
        pv = None

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "simulator", "full_reservoir_simulator",
                                "GPU_reservoir_simulator", "cuda", "scripts"))   # ecl, plot_norne, viz3d
import ecl
import plot_norne
import viz3d
_RELABEL = []
if os.environ.get("NVRS_REF_LABEL"):
    _ref = os.environ["NVRS_REF_LABEL"]
    _cmp = os.environ.get("NVRS_CMP_LABEL", "NVRS-CUDA")
    _RELABEL = [("OPM Flow vs NVRS-CUDA", "%s vs %s" % (_ref, _cmp)),
                ("OPM - NVRS", "%s - %s" % (_ref, _cmp)),
                ("OPM − NVRS", "%s − %s" % (_ref, _cmp)),
                ("OPM Flow", _ref),
                ("NVRS-CUDA (AmgX)", _cmp),
                ("NVRS-CUDA (AMGX)", _cmp),
                ("NVRS-CUDA", _cmp)]
    import matplotlib.text as _mtext
    _set_text = _mtext.Text.set_text

    def _relabelled(self, s):
        _set_text(self, relabel(s) if isinstance(s, str) else s)
    _mtext.Text.set_text = _relabelled


def relabel(s):
    for a, b in _RELABEL:
        s = s.replace(a, b)
    return s
DIFF_CMAP = "RdBu_r"
PANEL_DPI = int(os.environ.get("NVRS_PANEL_DPI", "130"))


def log(msg):
    print("[cmp] " + msg, flush=True)
_CGRID_CACHE = {}
_PVGRID_CACHE = {}


def _corner_point(cgrid_path, dims):
    """(X, Y, Z, ktop) on the index box, or None if there is no cgrid.bin."""
    key = (cgrid_path, dims)
    if key in _CGRID_CACHE:
        return _CGRID_CACHE[key]
    out = None
    try:
        # plot_norne already reads cgrid.bin onto the index box and finds the
        # shallowest layer -- the single-run report draws Norne with them.
        # Calling them beats keeping a second copy that can drift.
        nz, ny, nx = dims
        meta = {"nx": nx, "ny": ny, "nz": nz}
        X, Y, Z = plot_norne.coordinate_cubes(os.path.dirname(cgrid_path), meta)
        out = (X, Y, Z, plot_norne.top_layer(Z))
    except Exception as exc:
        log("  ! corner-point geometry unusable (%s); drawing the index box"
            % exc)
        out = None
    _CGRID_CACHE[key] = out
    return out


def _pv_block_geometry(egrid_path, dims, target=None):
    """An exact-corner PyVista grid and optional fine-to-block reduction map.

    Native cells are retained by default up to 1.5 million cells.  The old
    10k target averaged SPE10 into 5x5x5 display blocks and visibly erased its
    lower-channel pressure structure.  Very large models can still request a
    bounded display grid with VIZ_TARGET_CELLS.
    """
    if pv is None or not egrid_path or not os.path.exists(egrid_path):
        return None
    if target is None:
        target = int(os.environ.get("VIZ_TARGET_CELLS", "1500000"))
    target = max(1, int(target))
    zex = float(os.environ.get("ZEXAG", "1"))
    key = (egrid_path, tuple(dims), target, zex)
    if key in _PVGRID_CACHE:
        return _PVGRID_CACHE[key]

    nz, ny, nx = dims
    rec = ecl.read_unformatted(egrid_path)
    first = lambda kw: next((v for k, _t, v in rec if k == kw), None)
    coord = first("COORD")
    zcorn = first("ZCORN")
    actnum = first("ACTNUM")
    if coord is None or zcorn is None:
        return None
    coord = np.asarray(coord, dtype=float).reshape((ny + 1, nx + 1, 6))
    zcorn = np.asarray(zcorn, dtype=float).reshape((2 * nz, 2 * ny, 2 * nx))
    active = (np.ones((nz, ny, nx), dtype=bool) if actnum is None else
              np.asarray(actnum).reshape((nz, ny, nx)) > 0)

    stride = max(1, int(np.ceil((nx * ny * nz / float(target)) ** (1.0 / 3.0))))
    nbi = (nx + stride - 1) // stride
    nbj = (ny + stride - 1) // stride
    nbk = (nz + stride - 1) // stride
    nfull = nbi * nbj * nbk
    fine_id = np.broadcast_to(
        (np.arange(nx)[None, None, :] // stride)
        + nbi * ((np.arange(ny)[None, :, None] // stride)
                 + nbj * (np.arange(nz)[:, None, None] // stride)),
        (nz, ny, nx)).ravel()
    occupancy = np.bincount(fine_id, weights=active.ravel().astype(float),
                            minlength=nfull)
    live_ids = np.flatnonzero(occupancy > 0)
    bi = live_ids % nbi
    bj = (live_ids // nbi) % nbj
    bk = live_ids // (nbi * nbj)
    i0, j0, k0 = bi * stride, bj * stride, bk * stride
    i1 = np.minimum(i0 + stride - 1, nx - 1)
    j1 = np.minimum(j0 + stride - 1, ny - 1)
    k1 = np.minimum(k0 + stride - 1, nz - 1)

    corners = np.empty((live_ids.size, 8, 3), dtype=float)
    for c in range(8):
        a, b, cc = c & 1, (c >> 1) & 1, (c >> 2) & 1
        ii = i1 if a else i0
        jj = j1 if b else j0
        kk = k1 if cc else k0
        z = zcorn[2 * kk + cc, 2 * jj + b, 2 * ii + a]
        pillar = coord[jj + b, ii + a]
        xt, yt, zt = pillar[:, 0], pillar[:, 1], pillar[:, 2]
        xb, yb, zb = pillar[:, 3], pillar[:, 4], pillar[:, 5]
        dz = zb - zt
        frac = np.where(np.abs(dz) > 1e-12, (z - zt) / dz, 0.0)
        corners[:, c, 0] = xt + frac * (xb - xt)
        corners[:, c, 1] = yt + frac * (yb - yt)
        corners[:, c, 2] = z

    # Large projected map coordinates (Norne Y is about 7.3e6 m) make VTK's
    # off-screen camera/depth calculations lose a model only hundreds of
    # metres thick. Recenter for rendering; all distances and cell geometry
    # remain exact, and well coordinates receive the same offset below.
    xmid = 0.5 * (float(np.nanmin(corners[:, :, 0]))
                  + float(np.nanmax(corners[:, :, 0])))
    ymid = 0.5 * (float(np.nanmin(corners[:, :, 1]))
                  + float(np.nanmax(corners[:, :, 1])))
    corners[:, :, 0] -= xmid
    corners[:, :, 1] -= ymid
    zmid = 0.5 * (float(np.nanmin(corners[:, :, 2]))
                  + float(np.nanmax(corners[:, :, 2])))
    corners[:, :, 2] = -(corners[:, :, 2] - zmid) * zex
    vtk_order = np.array([0, 1, 3, 2, 4, 5, 7, 6])
    points = corners[:, vtk_order].reshape((-1, 3))
    conn = np.arange(points.shape[0], dtype=np.int64).reshape((-1, 8))
    cells = np.column_stack((np.full(live_ids.size, 8, dtype=np.int64),
                             conn)).ravel()
    ctypes = np.full(live_ids.size, pv.CellType.HEXAHEDRON, dtype=np.uint8)
    grid = pv.UnstructuredGrid(cells, ctypes, points)
    out = dict(grid=grid, fine_id=fine_id, live_ids=live_ids,
               nfull=nfull, active=active.ravel(), xy_origin=(xmid, ymid))
    _PVGRID_CACHE[key] = out
    return out


def _pv_block_values(field, geom):
    v = np.asarray(field, dtype=float).ravel()
    mask = np.isfinite(v) & geom["active"]
    sums = np.bincount(geom["fine_id"][mask], weights=v[mask],
                       minlength=geom["nfull"])
    count = np.bincount(geom["fine_id"][mask], minlength=geom["nfull"])
    avg = np.full(geom["nfull"], np.nan)
    np.divide(sums, count, out=avg, where=count > 0)
    return avg[geom["live_ids"]]


def _pv_full_surface(mesh):
    """Native-cell full-field envelope reduced to its external faces.

    The unstructured grid deliberately keeps eight corner points per cell so
    faults and pinches cannot accidentally weld across a discontinuity.  For
    SPE10 that is almost nine million vertices *per actor*.  Sending nine such
    actors to one VTK window can silently drop the first opaque actor (OPM
    pressure), and the stand-alone rock windows can lose their only actor.

    Exact point welding joins only coincident corners (not separated fault
    faces), after which extracting the boundary can actually remove buried
    faces.  The displayed colours remain native cell values -- no
    interpolation, averaging, scatter, or resampling -- while the rasterizer
    sees a small, robust Petrel-style filled full-field envelope instead of
    millions of invisible interior faces.
    """
    # Every hexahedron was constructed with private corner points so faults
    # cannot be welded accidentally.  Without this exact-coordinate merge,
    # VTK regards all six faces of every cell as external and extraction still
    # returns millions of quads for SPE10.
    mesh.cell_data["source_cell"] = np.arange(mesh.n_cells, dtype=np.int64)
    welded = mesh.clean(tolerance=0.0, produce_merge_map=False)
    return welded.extract_surface(pass_cellid=False, pass_pointid=False,
                                  algorithm="dataset_surface")


def _pv_surface_with_values(field, block):
    """A cheap scalar-specific view of the cached full-field envelope."""
    if "surface" not in block:
        surface = _pv_full_surface(block["grid"].copy(deep=False))
        # Cleaning retains the explicit source cell number and the
        # surface filter carries it to every visible face. Cache that mapping
        # with the topology: only the scalar array changes between columns,
        # rows, and report dates.
        source = np.asarray(surface.cell_data["source_cell"],
                            dtype=np.int64).copy()
        block["surface"] = surface
        block["surface_source"] = source
    mesh = block["surface"].copy(deep=False)
    values = _pv_block_values(field, block)
    mesh.cell_data["value"] = values[block["surface_source"]]
    return mesh


def _pv_changed_surface(field, baseline, block, threshold):
    """Boundary of native cells whose value changed by at least threshold."""
    values = _pv_block_values(field, block)
    initial = _pv_block_values(baseline, block)
    selected = np.flatnonzero(
        np.isfinite(values) & np.isfinite(initial)
        & (np.abs(values - initial) >= float(threshold)))
    if selected.size == 0:
        return None
    mesh = block["grid"].extract_cells(selected)
    mesh.cell_data["value"] = values[selected]
    # Selected neighbouring cells must share exact coincident points before
    # extracting their envelope, otherwise every buried face is rendered.
    mesh = mesh.clean(tolerance=0.0, produce_merge_map=False)
    return mesh.extract_surface(pass_cellid=False, pass_pointid=False,
                                algorithm="dataset_surface")


def _pv_well_tubes(well_xyz, bounds):
    """Batch dense well sets into one VTK actor per well type."""
    dz = max(bounds[5] - bounds[4], 1.0)
    radius = 0.0025 * max(bounds[1] - bounds[0], bounds[3] - bounds[2])
    grouped = {}
    for w, xw, yw, _zw in well_xyz:
        colour = {"prod": "#159447", "winj": "#1464d2",
                  "ginj": "#d62728", "inj": "#1464d2"}.get(
                      str(w.get("type", "prod")), "#20252b")
        line = pv.Line((xw, yw, bounds[4]),
                       (xw, yw, bounds[5] + 0.14 * dz))
        grouped.setdefault(colour, []).append(line.tube(radius=radius))
    return [(pv.merge(parts, merge_points=False), colour)
            for colour, parts in grouped.items()]


def _pv_merge_dense_scene(mesh, well_tubes, opacity, context=None):
    """One actor containing transparent context, result, and dense wells."""
    pieces = []
    if context is not None:
        context = context.copy(deep=False)
        context.cell_data["opacity"] = np.full(context.n_cells, 0.10)
        pieces.append(context)
    mesh = mesh.copy(deep=False)
    mesh.cell_data["opacity"] = np.full(mesh.n_cells, float(opacity))
    pieces.append(mesh)
    for tubes, _colour in well_tubes:
        tubes = tubes.copy(deep=False)
        tubes.cell_data["value"] = np.full(tubes.n_cells, np.nan)
        tubes.cell_data["opacity"] = np.ones(tubes.n_cells)
        pieces.append(tubes)
    return pv.merge(pieces, merge_points=False)


def _pv_xy_scale(X, Y, bounds):
    """Scale cgrid coordinates onto EGRID units (notably Norne ft -> m)."""
    ratios = []
    for values, span in ((X, bounds[1] - bounds[0]),
                         (Y, bounds[3] - bounds[2])):
        raw = float(np.nanmax(values) - np.nanmin(values))
        if raw > 0.0 and span > 0.0:
            ratios.append(span / raw)
    scale = float(np.median(ratios)) if ratios else 1.0
    # Active-cell-centre extents are slightly smaller than the full EGRID
    # corner extent, so their raw ratio is only a unit-system detector. Once
    # it identifies feet versus metres, use the exact conversion; applying
    # the approximate extent ratio to a 24-million-foot northing introduces a
    # false offset of hundreds of kilometres.
    if 0.25 < scale < 0.40:
        return 0.3048
    return 1.0 if 0.80 < scale < 1.25 else scale


def _pv_reservoir_camera(plotter, zoom=1.08):
    """Reference-style reservoir view: azimuth -105°, elevation 40°."""
    azim = math.radians(float(os.environ.get("VIZ_AZIM", "-105")))
    elev = math.radians(float(os.environ.get("VIZ_ELEV", "40")))
    bounds = plotter.bounds
    centre = np.array([(bounds[0] + bounds[1]) * 0.5,
                       (bounds[2] + bounds[3]) * 0.5,
                       (bounds[4] + bounds[5]) * 0.5])
    radius = 2.5 * max(bounds[1] - bounds[0], bounds[3] - bounds[2],
                       bounds[5] - bounds[4], 1.0)
    direction = np.array([math.cos(elev) * math.cos(azim),
                          math.cos(elev) * math.sin(azim),
                          math.sin(elev)])
    plotter.camera_position = [centre + radius * direction, centre,
                               (0.0, 0.0, 1.0)]
    plotter.camera.parallel_projection = True
    plotter.reset_camera()
    plotter.camera.zoom(zoom)


def _draw_top_surface(ax, geom, field, vlo, vhi, cmap, wells, elev, azim,
                    label_sep=0.055, label_wells=True, label_fontsize=None):
    """The reservoir's top surface, coloured by `field` (nz, ny, nx).

    The matplotlib renderer the reports used until 15 September, restored as
    the fallback for machines without PyVista: the sampled cell cloud that
    replaced it drew a few thousand translucent squares, which on Norne read
    as loose sticks rather than a field.  NVRS_FALLBACK_ZEXAG sets its
    vertical exaggeration (default 12, as before).

    `label_sep` is the smallest gap between two well labels, as a fraction of
    the field's extent.  Names closer than that are dropped rather than drawn
    on top of each other.
    """
    placed = []
    X, Y, Z, ktop = geom
    zex = float(os.environ.get("NVRS_FALLBACK_ZEXAG", "12"))
    Zt = Z[:, :, ktop]
    zmid = np.nanmean(Zt)
    Zs = zmid + (Zt - zmid) * zex
    # field is (nz, ny, nx); the geometry is (nx, ny, nz).
    Ct = np.asarray(field)[ktop].T
    span = (vhi - vlo) or 1.0
    fl = (Ct - vlo) / span
    cols = plt.get_cmap(cmap)(np.ma.masked_invalid(np.clip(fl, 0.0, 1.0)))
    cols[~np.isfinite(Ct), :3] = 1.0
    ax.plot_surface(X[:, :, ktop], Y[:, :, ktop], Zs, facecolors=cols,
                    edgecolor="none", shade=True, rstride=1, cstride=1,
                    antialiased=False)
    ax.set_facecolor("white")
    for lim, arr in ((ax.set_xlim, X), (ax.set_ylim, Y)):
        lim(np.nanmin(arr), np.nanmax(arr))
    zlo, zhi = float(np.nanmin(Zs)), float(np.nanmax(Zs))
    if zhi > zlo:
        ax.set_zlim(zlo, zhi)
    ax.view_init(elev, azim)
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    nx, ny = X.shape[0], X.shape[1]
    # Low enough that the tallest label still clears the axes title.
    # The sticks used to reach a quarter of the field's relief above it and
    # the names then sat on top of the heading.
    ztop = zhi + 0.10 * (zhi - zlo + 1.0)
    xspan = float(np.nanmax(X) - np.nanmin(X)) or 1.0
    yspan = float(np.nanmax(Y) - np.nanmin(Y)) or 1.0
    # Sticks in 3-D now; names later, in 2-D.
    #
    # Names are laid out by place_well_labels(), called just before the figure
    # is saved: colour bars and tight_layout move and shrink the axes after
    # this function returns, and names placed against the old axes box ended
    # up overlapping.  Here only the stick tops are recorded.
    tops = []
    for w in (wells or []):
        col = {"prod": "green", "winj": "blue", "ginj": "red",
               "inj": "blue"}.get(str(w.get("type", "prod")), "black")
        i, j = int(w.get("i", 0)) - 1, int(w.get("j", 0)) - 1
        if not (0 <= i < nx and 0 <= j < ny):
            continue
        xw, yw, zw = X[i, j, ktop], Y[i, j, ktop], Zs[i, j]
        if not (np.isfinite(xw) and np.isfinite(yw) and np.isfinite(zw)):
            continue
        ax.plot([xw, xw], [yw, yw], [zw, ztop], col, linewidth=1.2)
        tops.append((float(xw), float(yw), float(ztop),
                     str(w.get("name", "")), col))
    if label_wells:
        ax._nvrs_well_tops = tops
        ax._nvrs_label_fs = label_fontsize


def place_well_labels(fig):
    """Lay out every recorded well name on `fig` without overlap.

    Call immediately before savefig, after colour bars and tight_layout.
    Each stick top is projected to the screen and its name goes in the
    nearest free slot: straight above in tiers, then sideways, then below,
    never into the top 6% of the axes where the title sits and never outside
    them.  A thin leader line joins a moved name to its stick.  Names are
    bold (NVRS_WELL_LABEL_FONTSIZE, default 6.5 pt; smaller in dense grids).
    """
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d import proj3d
    for ax in fig.axes:
        tops = getattr(ax, "_nvrs_well_tops", None)
        if not tops:
            continue
        fs = ax._nvrs_label_fs or float(
            os.environ.get("NVRS_WELL_LABEL_FONTSIZE", "6.5"))
        proj = ax.get_proj()
        ax_w = max(ax.bbox.width, 1.0)
        ax_h = max(ax.bbox.height, 1.0)
        char_w = fs * 0.80 / 72.0 * fig.dpi / ax_w
        line_h = fs * 1.6 / 72.0 * fig.dpi / ax_h
        pts = []
        for xw, yw, zt, name, col in tops:
            xp, yp, _ = proj3d.proj_transform(xw, yw, zt, proj)
            ux, uy = ax.transAxes.inverted().transform(
                ax.transData.transform((xp, yp)))
            pts.append((ux, uy, name, col))
        boxes = []

        def free(b):
            pad = 0.010
            return all(b[2] + pad < o[0] or b[0] - pad > o[2] or
                       b[3] + pad < o[1] or b[1] - pad > o[3] for o in boxes)

        cands_rel = []
        for tier in range(24):
            for shift in (0.0, -0.6, 0.6, -1.2, 1.2, -1.8, 1.8, -2.4, 2.4):
                for sign in (1, -1):
                    cands_rel.append((tier + abs(shift) * 0.9 +
                                      (0.0 if sign > 0 else 3.0),
                                      tier, shift, sign))
        cands_rel.sort(key=lambda c: c[0])
        for ux, uy, name, col in sorted(pts, key=lambda t: (t[1], t[0])):
            if not name:
                continue
            wbox = len(name) * char_w + 0.014
            spot = None
            for _c, tier, shift, sign in cands_rel:
                ly = (uy + 0.015 + tier * line_h * 1.15 if sign > 0 else
                      uy - 0.015 - line_h - tier * line_h * 1.15)
                lx = ux + shift * wbox
                b = (lx - wbox / 2, ly, lx + wbox / 2, ly + line_h)
                if b[3] > 0.94 or b[1] < 0.02 or b[0] < 0.0 or b[2] > 1.0:
                    continue
                if free(b):
                    spot = (lx, ly, b)
                    break
            if spot is None:
                continue          # no free slot left: the stick stays unnamed
            lx, ly, b = spot
            boxes.append(b)
            if abs(lx - ux) > 1e-6 or ly - uy > 0.02 or ly < uy:
                fig.add_artist(Line2D([ux, lx], [uy, ly + (0 if ly > uy else line_h)],
                                      transform=ax.transAxes, color=col,
                                      linewidth=0.5, alpha=0.8, zorder=19))
            ax.text2D(lx, ly, name, transform=ax.transAxes, color=col,
                      weight="bold", fontsize=fs, ha="center", va="bottom",
                      zorder=20, clip_on=False,
                      bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                ec=col, lw=0.4, alpha=0.9))
        ax._nvrs_well_tops = None


def _draw_structure(ax, geom, field, vlo, vhi, cmap, wells, elev, azim,
                    label_sep=0.055, label_wells=True, label_fontsize=None):
    """A sampled physical-coordinate cell cloud coloured by `field`."""
    X, Y, Z, ktop = geom
    # Physical coordinates are the default.  Vertical exaggeration remains an
    # explicit opt-in (for example ZEXAG=12) rather than silently changing the
    # model's aspect ratio in an accuracy comparison.
    zex = float(os.environ.get("ZEXAG", "1"))
    zraw_lo, zraw_hi = float(np.nanmin(Z)), float(np.nanmax(Z))
    zmid = 0.5 * (zraw_lo + zraw_hi)
    Zs = zmid + (Z - zmid) * zex
    Zt = Zs[:, :, ktop]
    # field is (nz, ny, nx); the geometry is (nx, ny, nz).
    span = (vhi - vlo) or 1.0
    colour = plt.get_cmap(cmap)
    # A thin field (Norne: 22 layers) reads best as its top surface, drawn the
    # way these reports drew it before the PyVista renderer arrived.  A thick
    # model (SPE10: 85 layers) keeps the sampled cloud below, whose point is
    # the interior.  NVRS_FALLBACK_3D=surface|cloud forces either.
    style = os.environ.get("NVRS_FALLBACK_3D", "auto").lower()
    if style == "surface" or (style == "auto" and X.shape[2] <= 40):
        _draw_top_surface(ax, geom, field, vlo, vhi, cmap, wells, elev, azim,
                          label_sep=label_sep, label_wells=label_wells,
                          label_fontsize=label_fontsize)
        return
    # Plot cells throughout the volume, not a skin.  Roughly 20k points keeps
    # 41-frame reports responsive while sampling every logical direction and
    # retaining the exact corner-point centroids.  This is especially useful
    # for SPE10: its flat top contains no information about its 85 K layers.
    target = 20000.0
    stride = max(1, int(np.ceil((X.size / target) ** (1.0 / 3.0))))
    sl = (slice(None, None, stride),) * 3
    values = np.asarray(field).transpose(2, 1, 0)[sl]
    xs, ys, zs = X[sl], Y[sl], Zs[sl]
    live = (np.isfinite(xs) & np.isfinite(ys) & np.isfinite(zs)
            & np.isfinite(values))
    rgba = colour(np.clip((values[live] - vlo) / span, 0.0, 1.0))
    rgba[:, 3] = 0.34
    ax.scatter(xs[live], ys[live], zs[live], c=rgba, s=3.0,
               marker="s", linewidths=0, depthshade=False,
               rasterized=True)
    ax.set_facecolor("white")
    for lim, arr in ((ax.set_xlim, X), (ax.set_ylim, Y)):
        lim(np.nanmin(arr), np.nanmax(arr))
    zlo, zhi = float(np.nanmin(Zs)), float(np.nanmax(Zs))
    if zhi > zlo:
        ax.set_zlim(zlo, zhi)
    # mplot3d defaults to a nearly cubic display box even when X spans 3,000
    # ft and Y spans 11,000 ft. Preserve physical X:Y:Z (or the explicitly
    # requested ZEXAG above) instead of drawing index geometry.
    xspan = float(np.nanmax(X) - np.nanmin(X)) or 1.0
    yspan = float(np.nanmax(Y) - np.nanmin(Y)) or 1.0
    zspan = zhi - zlo if zhi > zlo else min(xspan, yspan) * 0.02
    ax.set_box_aspect((xspan, yspan, zspan))
    ax.view_init(elev, azim)
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    nx, ny = X.shape[0], X.shape[1]
    # Low enough that the tallest label still clears the axes title.
    # The sticks used to reach a quarter of the field's relief above it and
    # the names then sat on top of the heading.
    ztop = zhi + 0.10 * (zhi - zlo + 1.0)
    for w in (wells or []):
        col = {"prod": "green", "winj": "blue", "ginj": "red",
               "inj": "blue"}.get(str(w.get("type", "prod")), "black")
        i, j = int(w.get("i", 0)) - 1, int(w.get("j", 0)) - 1
        if not (0 <= i < nx and 0 <= j < ny):
            continue
        xw, yw, zw = X[i, j, ktop], Y[i, j, ktop], Zt[i, j]
        if not (np.isfinite(xw) and np.isfinite(yw) and np.isfinite(zw)):
            continue
        ax.plot([xw, xw], [yw, yw], [zw, ztop], col, linewidth=1.4)


def _panel_worker_pyvista(job, block):
    """Petrel-style filled, translucent hexahedral block-model panel."""
    (path, title, rows, wells, _elev, _azim, cgrid_path, _dims,
     _egrid_path) = job
    nrow = len(rows)
    # Keep each of the three side-by-side reservoir views large enough to
    # inspect channels and fronts in the embedded report. The old 1472 px
    # canvas left fewer than 500 pixels per model after scalar bars/margins.
    plotter = pv.Plotter(off_screen=True, shape=(nrow, 3),
                         window_size=(1800, max(1120, 400 * nrow)),
                         border=False)
    plotter.set_background("#f4f6f8")
    # VTK 9.7's off-screen/Xvfb depth-peeling path silently drops the first
    # mesh actor in a render window.  That made OPM pressure blank while the
    # later NVRS actor survived. These are boundary-only full-field surfaces, so
    # ordinary alpha blending is both sufficient and reliable.
    opacity = float(os.environ.get("BLOCK_OPACITY", "0.62"))
    zex = float(os.environ.get("ZEXAG", "1"))
    geometry_note = ("physical X:Y:Z" if abs(zex - 1.0) <= 1e-12
                     else "physical X:Y; Z x%g" % zex)
    columns = ("OPM Flow", "NVRS-CUDA", "OPM - NVRS")

    # Well trajectories use the same physical centroids as the simulator.
    well_xyz = []
    cg = _corner_point(cgrid_path, _dims) if cgrid_path else None
    if cg is not None:
        X, Y, Z, ktop = cg
        xorigin, yorigin = block.get("xy_origin", (0.0, 0.0))
        xy_scale = _pv_xy_scale(X, Y, block["grid"].bounds)
        zmid = 0.5 * (float(np.nanmin(Z)) + float(np.nanmax(Z)))
        ztop = zmid + (Z[:, :, ktop] - zmid) * zex
        for w in wells or []:
            i, j = int(w.get("i", 0)) - 1, int(w.get("j", 0)) - 1
            if 0 <= i < X.shape[0] and 0 <= j < X.shape[1]:
                if np.isfinite(X[i, j, ktop]) and np.isfinite(ztop[i, j]):
                    well_xyz.append((w, float(X[i, j, ktop] * xy_scale
                                              - xorigin),
                                     float(Y[i, j, ktop] * xy_scale
                                           - yorigin),
                                     float(ztop[i, j])))

    bounds = block["grid"].bounds
    dz = max(bounds[5] - bounds[4], 1.0)
    well_tubes = _pv_well_tubes(well_xyz, bounds)
    dense_wells = len(well_xyz) > 12
    for r, row in enumerate(rows):
        label, cmap, a, b, d = row[:5]
        is_pressure = label.lower().startswith("pressure")
        evolution_threshold = (float(os.environ.get(
            "PRESSURE_EVOLUTION_THRESHOLD", "1000")) if is_pressure else
            float(os.environ.get("SATURATION_EVOLUTION_THRESHOLD", "0.05")))
        lo = (float(row[5]) if len(row) >= 8 else
              float(min(np.nanmin(a), np.nanmin(b))))
        hi = (float(row[6]) if len(row) >= 8 else
              float(max(np.nanmax(a), np.nanmax(b))))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-30:
            hi = lo + 1e-30
        dm = (float(row[7]) if len(row) >= 8 else
              float(np.nanmax(np.abs(d))))
        if not np.isfinite(dm) or dm < 1e-30:
            dm = 1e-30
        for c, (field, cm_, vlo, vhi) in enumerate(
                ((a, cmap, lo, hi), (b, cmap, lo, hi),
                 (d, DIFF_CMAP, -dm, dm))):
            plotter.subplot(r, c)
            # Show the complete reservoir envelope. The cached boundary is a
            # rendering optimisation only; scalars remain cell-centred and at
            # native resolution. Applying the same geometry to every row also
            # prevents pressure and saturation panels from implying different
            # spatial support.
            mesh = _pv_surface_with_values(field, block)
            # OPM and NVRS use identical Turbo maps and identical limits in
            # columns 1 and 2.  Column 3 gets an explicitly named delta legend;
            # previously it repeated `label`, making blue-white-red appear to
            # be the pressure/saturation scale.
            bar_title = (label + "\nshared scale"
                         if c < 2 else
                         "Δ %s\nOPM - NVRS" % label)
            sb = dict(title=bar_title, title_font_size=9, label_font_size=7,
                      n_labels=3, fmt="%.3g", vertical=True,
                      position_x=0.86, position_y=0.12,
                      width=0.09, height=0.68)
            changed = None
            if c < 2 and len(row) >= 10:
                changed = _pv_changed_surface(
                    field, row[8 + c], block, evolution_threshold)
                # A quiet full-field shell preserves reservoir context while
                # the opaque changed-cell envelope exposes the moving front.
                # Dense Norne well sets use a single composite actor below:
                # VTK 9.7 off-screen drops this geometry when a renderer has
                # multiple actors. Per-cell opacity keeps the complete field
                # visible without creating another actor.
                if not dense_wells:
                    plotter.add_mesh(
                        mesh, color="#c7cdd3", style="surface", opacity=0.10,
                        show_edges=False, lighting=True, ambient=0.45,
                        diffuse=0.55, show_scalar_bar=False, reset_camera=True)
            display_mesh = changed if changed is not None else mesh
            if dense_wells:
                display_mesh = _pv_merge_dense_scene(
                    display_mesh, well_tubes,
                    0.92 if changed is not None else
                    (1.0 if is_pressure else opacity),
                    context=mesh if changed is not None else None)
            plotter.add_mesh(
                display_mesh, scalars="value", cmap=cm_, clim=(vlo, vhi),
                style="surface",
                opacity=("opacity" if dense_wells else
                         (0.92 if changed is not None else
                          (1.0 if is_pressure else opacity))),
                show_edges=False,
                lighting=True, ambient=0.28, diffuse=0.72, specular=0.18,
                specular_power=18.0,
                nan_color="#263238", nan_opacity=(1.0 if dense_wells else 0.0),
                interpolate_before_map=False,
                show_scalar_bar=True, scalar_bar_args=sb, reset_camera=True)
            if not dense_wells:
                for tubes, colour in well_tubes:
                    plotter.add_mesh(tubes, color=colour, lighting=True,
                                     reset_camera=False)
            heading = "%s: %s" % (columns[c], label)
            if c < 2:
                unit = " psi" if is_pressure else ""
                heading += ", |change from t0| ≥ %g%s" % (
                    evolution_threshold, unit)
            else:
                heading += (", opaque full field" if is_pressure
                            else ", translucent full field")
            if r == 0 and c == 0:
                heading += "\n%s | %s" % (title, geometry_note)
            plotter.add_text(heading, position="upper_left", font_size=8,
                             color="#20252b")
            _pv_reservoir_camera(plotter, zoom=1.18)

    plotter.screenshot(path, transparent_background=False)
    plotter.close()
    return path


def _injector_cell(wells):
    """0-based (i, j) of the first injector, where a movie's cut-away goes."""
    for w in wells or []:
        if "inj" in str(w.get("type", "")).lower():
            try:
                return int(w["i"]) - 1, int(w["j"]) - 1
            except (KeyError, TypeError, ValueError):
                continue
    return None


def _panel_worker(job):
    """Render one report step's panel.  Runs in a worker process."""
    (path, title, rows, wells, elev, azim, cgrid_path, dims, egrid_path) = job
    if pv is not None:
        try:
            block = _pv_block_geometry(egrid_path, dims)
            if block is not None:
                return _panel_worker_pyvista(job, block)
        except Exception as exc:
            log("  ! PyVista block renderer failed (%s); using fallback" % exc)
    geom = _corner_point(cgrid_path, dims) if cgrid_path else None
    # A thick grid is drawn as voxel blocks even when it wrote corner-point
    # geometry: SPE10 comes in through a field deck (85 layers), and on the
    # corner-point path its interior became a sparse cloud of sticks.  Thin
    # corner-point fields (Norne, 22 layers) keep the surface renderer.
    if (geom is not None and geom[0].shape[2] > 40
            and os.environ.get("NVRS_FALLBACK_3D", "auto").lower() == "auto"):
        geom = None
    nrow = len(rows)
    fig = plt.figure(figsize=(15.5, 3.5 * nrow), dpi=95)
    # right < 1 leaves room for the difference colourbar's tick labels, which
    # sit outside the bar itself and are otherwise clipped by the figure edge.
    fig.subplots_adjust(left=0.035, right=0.945,
                        top=0.94 if geom is not None else 0.87,
                        bottom=0.01, wspace=0.02, hspace=0.02)
    for r, row in enumerate(rows):
        label, cmap, a, b, d = row[:5]
        # Shared scale across the two simulators so the eye compares colour to
        # colour.  When render_panels supplies global limits, every time step
        # also maps a value to that same colour.
        lo = (float(row[5]) if len(row) >= 8 else
              float(np.nanmin(b)) if a is None else
              float(min(np.nanmin(a), np.nanmin(b))))
        hi = (float(row[6]) if len(row) >= 8 else
              float(np.nanmax(b)) if a is None else
              float(max(np.nanmax(a), np.nanmax(b))))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-30:
            hi = lo + 1e-30
        m = (float(row[7]) if len(row) >= 8 else
             1e-30 if d is None else float(np.nanmax(np.abs(d))))
        if not np.isfinite(m) or m < 1e-30:
            m = 1e-30

        axes = []
        for c, (field, cm_, vlo, vhi) in enumerate(
                ((a, cmap, lo, hi), (b, cmap, lo, hi),
                 (d, DIFF_CMAP, -m, m))):
            ax = fig.add_subplot(nrow, 3, r * 3 + c + 1, projection="3d")
            if field is None:
                # NVRS ran past the end of Flow's output: no Flow field and
                # no difference at this time, said in place of the block.
                ax.set_axis_off()
                ax.text2D(0.5, 0.5, "no OPM Flow output\nat this time",
                          transform=ax.transAxes, ha="center", va="center",
                          fontsize=12, color="#777777")
            elif geom is not None:
                _draw_structure(ax, geom, field, vlo, vhi, cm_, wells,
                                elev, azim, label_wells=(r == 0 and c == 0),
                                label_fontsize=5.5)
            else:
                # Cartesian grid (BENCH, SPE10): the block drawn face by
                # face, cut away to the injector's column so the moving
                # front shows (the closed block's faces barely change).
                # Well sticks on every panel, names only in row 1, column 1.
                viz3d.draw_voxels(ax, np.nan_to_num(field, nan=vlo),
                                  wells=wells, vmin=vlo, vmax=vhi, cmap=cm_,
                                  elev=elev, azim=azim, well_fontsize=8,
                                  axis_labels=False,
                                  label_wells=(r == 0 and c == 0),
                                  cut=_injector_cell(wells))
            if r == 0:
                # The voxel block's well names stand above its top face, so
                # its titles sit higher to clear them.
                ax.set_title(("OPM Flow", "NVRS-CUDA",
                              "OPM − NVRS")[c], fontsize=13,
                             pad=14 if geom is not None else 30)
            axes.append(ax)

        # Name the row down the left edge; without axis labels there is
        # otherwise nothing tying a row to its variable except the colourbar.
        pos = axes[0].get_position()
        fig.text(0.012, pos.y0 + pos.height / 2, label, rotation=90,
                 va="center", ha="center", fontsize=12)

        sm = cm.ScalarMappable(cmap=plt.get_cmap(cmap),
                               norm=matplotlib.colors.Normalize(lo, hi))
        sm.set_array([])
        fig.colorbar(sm, ax=axes[:2], fraction=0.020, pad=0.02, label=label)
        if d is not None:
            sd = cm.ScalarMappable(cmap=plt.get_cmap(DIFF_CMAP),
                                   norm=matplotlib.colors.Normalize(-m, m))
            sd.set_array([])
            fig.colorbar(sd, ax=axes[2], fraction=0.030, pad=0.02,
                         label="Δ " + label)

    fig.suptitle(title, fontsize=16, y=0.995)
    place_well_labels(fig)
    fig.savefig(path, dpi=PANEL_DPI)
    plt.close(fig)
    return path

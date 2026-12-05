"""
Potential assignments.

For every tile, which targets each fiber *could* have reached, whether or not it did. This is
the denominator the assignment is measured against, and it does not depend on the alternative
ledgers at all: it is a property of the focal plane, the tile pointing and the target catalog.

Collisions are recorded too: a target a fiber can reach, but only by colliding with a
neighbouring positioner, is not really available.
"""

import os
from pathlib import Path
import bisect
import logging
import time
from datetime import datetime, timezone

import numpy as np

from .targets import read_targets

from . import utils


logger = logging.getLogger('altmtl.pota')


#: The focal plane radius, with the margin the real survey uses when selecting targets per tile.
TILE_RADIUS_MARGIN = 1.1


def _parse_datetime(date):
    """Parse a fiberassign run date, assuming utc when it carries no timezone."""
    try:
        return datetime.strptime(date, '%Y-%m-%dT%H:%M:%S%z')
    except ValueError:
        return datetime.strptime(date, '%Y-%m-%dT%H:%M:%S').replace(tzinfo=timezone.utc)


class _HardwareCache(object):
    """
    Focal plane state, keyed by the time range it is valid over.

    Loading the hardware takes seconds, and the thousands of tiles of a survey share a few
    hundred distinct run dates, so this is worth caching.
    """
    def __init__(self, margins=None):
        """Start an empty cache, with the exclusion ``margins`` (fiberassign's defaults if ``None``)."""
        if margins is None:
            from fiberassign.hardware import get_default_exclusion_margins
            margins = get_default_exclusion_margins()
        self.margins = margins
        self.ranges = []

    def get(self, rundate):
        """Return the focal plane state at ``rundate``: the cached one whose validity range holds it, else loaded and cached."""
        from fiberassign.hardware import load_hardware

        date = _parse_datetime(rundate)
        for start, stop, hardware in self.ranges:
            if start <= date and (stop is None or stop > date):
                return hardware
        hardware, start, stop = load_hardware(rundate=rundate, add_margins=self.margins, get_time_range=True)
        self.ranges.append((start, stop, hardware))
        return hardware


def embed_sphere(ra, dec):
    """
    Return the unit vectors of sky coordinates, which is what a tree over the sky has to be built on.

    Parameters
    ----------
    ra, dec : array
        Positions, in degrees.

    Returns
    -------
    vectors : array
        Of shape ``(..., 3)``.
    """
    phi = np.radians(np.asarray(ra, dtype='f8'))
    theta = np.radians(90. - np.asarray(dec, dtype='f8'))
    return np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                     np.cos(theta)], axis=-1)


def build_target_tree(targets):
    """
    A tree over every target, to be queried once per tile.

    Built in the parent and inherited by the workers at fork, so it is paid for once a mock
    rather than once a tile. The point of a tree is many queries against one build;
    ``desimodel.footprint.find_points_radec`` does the opposite, building one over the
    candidates of a declination slice to ask about the single point of a tile centre.
    """
    from scipy.spatial import cKDTree
    return cKDTree(embed_sphere(targets['RA'], targets['DEC']))


def get_targets_in_tile(targets, tile, tile_radius=None, tree=None):
    """
    Return the targets of ``targets`` within one tile.

    Without ``tree``, ``targets`` must be sorted by declination: the search is narrowed by declination first, with a bisection,
    which is what makes this affordable over a survey's worth of tiles, then cut on the angular distance to the tile centre.

    Parameters
    ----------
    targets : array
        Target catalog, with 'RA' and 'DEC', sorted by declination without ``tree``.
    tile : row
        The tile, with 'RA' and 'DEC'.
    tile_radius : float, default=None
        Half-width of the declination slice, in degrees; defaults to the focal plane radius times :data:`TILE_RADIUS_MARGIN`.
    tree : scipy.spatial.cKDTree, default=None
        Tree over ``targets`` (:func:`build_target_tree`), queried once instead of the declination slice.

    Returns
    -------
    targets : array
        The targets within the focal plane radius of the tile centre.
    """
    import desimodel.focalplane

    # Two radii, as before: the declination slice is padded by the margin so that it safely
    # holds everything the tile reaches, and the angular cut below is at the true tile radius.
    cut_radius = desimodel.focalplane.get_tile_radius_deg()
    if tile_radius is None:
        tile_radius = cut_radius * TILE_RADIUS_MARGIN
    threshold = 2. * np.sin(np.radians(cut_radius) / 2.)
    if tree is not None:
        # One query against the tree of the whole catalog: no declination slice to stream, and
        # workers=1 because the query is a single point and the pool is already full
        index = tree.query_ball_point(embed_sphere(tile['RA'], tile['DEC']), threshold,
                                      workers=1)
        return targets[np.sort(np.asarray(index, dtype='i8'))]

    dec = targets['DEC']
    start = bisect.bisect_left(dec, tile['DEC'] - tile_radius)
    stop = bisect.bisect_left(dec, tile['DEC'] + tile_radius, lo=start)
    # The angular cut, written out rather than asked of desimodel.footprint.find_points_radec:
    # that builds a tree over every candidate the declination slice holds, about a million of
    # them here, and then queries it at the one point of the tile centre. A tree is the wrong
    # shape for one query, and the same cut is a few operations on the slice.
    ra = np.radians(np.asarray(targets['RA'][start:stop + 1], dtype='f8'))
    sin_dec = np.sin(np.radians(np.asarray(dec[start:stop + 1], dtype='f8')))
    cos_dec = np.sqrt(1. - sin_dec**2)
    tile_ra, tile_dec = np.radians(tile['RA']), np.radians(tile['DEC'])
    # Compared on the chord, as the tree does, which is better conditioned near the edge than
    # the cosine of a small separation
    chord2 = 2. - 2. * (sin_dec * np.sin(tile_dec)
                        + cos_dec * np.cos(tile_dec) * np.cos(ra - tile_ra))
    index = np.flatnonzero(chord2 <= threshold**2)
    return targets[start + index]


def _add_assignment_columns(targets):
    """Add the columns fiberassign needs but a mock target catalog may not carry."""
    from astropy.table import Table

    targets = Table(targets)
    defaults = {'DESI_TARGET': 2, 'NUMOBS_INIT': 0, 'NUMOBS_MORE': 1, 'PRIORITY': 3400}
    for name, value in defaults.items():
        if name not in targets.colnames:
            targets[name] = np.full(len(targets), value, dtype='i8')
    if 'SUBPRIORITY' not in targets.colnames:
        targets['SUBPRIORITY'] = np.random.uniform(size=len(targets))
    # Forced rather than defaulted: the value has to match what the tile is loaded with below.
    targets['OBSCONDITIONS'] = np.full(len(targets), 516, dtype='i8')
    return targets


#: What a worker needs, set before the pool is made so each inherits it at fork. A nested
#: function would be simpler and cannot be pickled.
_context = {}


def _one_tile(args):
    """One tile, taking everything but the tile itself from the inherited context."""
    tile, header = args
    return np.array(compute_potential_assignments_one_tile(
        tile, _context['targets'], _context['columns'], _context['hardware_cache'], header,
        _context['tile_temp_dir'], collisions=_context['collisions'], tree=_context['tree'],
        fba_use_fabs=_context['fba_use_fabs']))


def compute_potential_assignments_one_tile(tile, targets, columns, hardware_cache,
                                           header, tile_temp_dir, collisions=True,
                                           survey='main', tree=None, fba_use_fabs=None):
    """
    Return the potential assignments of one tile, as a structured array.

    Parameters
    ----------
    tile : astropy.table.Row
        Tile to process.

    targets : array
        Target catalog, sorted by declination.

    columns : list
        Target columns to carry through to the output.

        Directory the per-tile target file is written to.

    hardware_cache : _HardwareCache
        Cache of focal plane states.

    header : dict
        Header of the real fiberassign file of this tile.

    tile_temp_dir : str
        Directory the single-tile footprint file is written to.

    collisions : bool, default=True
        Whether to flag target-fiber pairs that can only be reached through a collision.

    fba_use_fabs : int, default=None
        fiberassign's ``FIBERASSIGN_USE_FABS``, which sets the inner keep-out radius of a positioner: 0 the integer ``abs`` of the
        difference of its arm lengths (zero for nearly all of them), as the survey ran before 2025-05-12, 1 the float one. ``None``:
        from the tile's run date (fiberassign.utils.get_fba_use_fabs), as fiberassign's own assignment sets it.

    Returns
    -------
    potential : astropy.table.Table
        One row per reachable target-location pair.
    """
    import fitsio
    from astropy.table import Table, join
    from fiberassign.tiles import load_tiles
    from fiberassign.targets import Targets, TargetsAvailable, LocationsAvailable, create_tagalong, \
        load_target_table, targets_in_tiles
    from fiberassign.assign import Assignment

    tileid = int(tile['TILEID'])
    utils.mkdir(tile_temp_dir)
    if fba_use_fabs is None:
        from fiberassign.utils import get_fba_use_fabs
        fba_use_fabs = get_fba_use_fabs(header['RUNDATE'])
    # Read by the positioner reach test at each call. fiberassign's assignment sets it from the run date (parse_assign); loading
    # the hardware directly, as here, does not, and left unset it means 1, whatever the run date.
    os.environ['FIBERASSIGN_USE_FABS'] = str(int(fba_use_fabs))

    tile_targets = _add_assignment_columns(get_targets_in_tile(targets, tile, tree=tree))
    # As a plain structured array: writing it to FITS and reading it back used to do this
    # implicitly, and the join below carries whatever it is given into the output.
    target_table = tile_targets[columns].as_array()
    if len(target_table) == 0:
        # fiberassign never returns on a tile without targets (a sparse catalog, or a tile at
        # the edge of a patch): the empty table, with the columns and order of a full one.
        potential = Table([np.zeros(0, dtype='i8')] * 3, names=['LOCATION', 'FIBER', 'TARGETID'])
        for name in target_table.dtype.names:
            if name != 'TARGETID': potential[name] = target_table[name]
        if collisions: potential['COLLISION'] = np.zeros(0, dtype='?')
        potential['TILEID'] = np.zeros(0, dtype='i8')
        return potential

    footprint_fn = Path(tile_temp_dir) / '{:d}-tiles.fits'.format(tileid)
    if not Path(footprint_fn).is_file():
        footprint = Table(tile)
        footprint['OBSCONDITIONS'] = 516
        footprint['IN_DESI'] = 1
        footprint['MTLTIME'] = header['MTLTIME']
        footprint['FA_RUN'] = header['FA_RUN']
        footprint['PROGRAM'] = header['FAPRGRM'].upper() if 'FAPRGRM' in header else 'DARK'
        # Through a temporary name and a rename, which is atomic: the guard above is a
        # check and not a lock, so with a pool of workers a reader can otherwise reach a file
        # another one is halfway through writing, and load_tiles rejects it as corrupt.
        # The format is named rather than inferred: the temporary name does not end in .fits,
        # and astropy infers from the extension.
        tmp_footprint_fn = Path('{}.{:d}.tmp'.format(footprint_fn, os.getpid()))
        footprint.write(tmp_footprint_fn, format='fits', overwrite=True)
        os.replace(tmp_footprint_fn, footprint_fn)

    hardware = hardware_cache.get(header['RUNDATE'])
    # str(): desimodel.io.load_tiles formats the name, so it cannot take a Path.
    tiles = load_tiles(tiles_file=str(footprint_fn), obsha=header['FA_HA'], obstheta=header['FIELDROT'],
                       select=[tileid])

    tgs = Targets()
    tagalong = create_tagalong(plate_radec=True)
    # Handed to fiberassign as an array rather than written out and read back. The file cost
    # three passes over the same rows -- one to write it, one inside fiberassign, one here --
    # for something this function has already built in memory.
    load_target_table(tgs, tagalong, tile_targets, survey=survey)

    targetid, x, y, xy_cs5 = targets_in_tiles(hardware, tgs, tiles, tagalong)
    targets_available = TargetsAvailable(hardware, tiles, targetid, x, y)
    locations_available = LocationsAvailable(targets_available)
    # No stuck-sky determination: a potential assignment is about reach, not about what a
    # positioner happened to be parked on.
    assignment = Assignment(tgs, targets_available, locations_available, {})

    available = assignment.targets_avail().tile_data(tileid)
    navailable = sum(len(available[location]) for location in available)
    fiber_of_location = dict(hardware.loc_fiber)

    potential = Table()
    potential['LOCATION'] = np.zeros(navailable, dtype='i8')
    potential['FIBER'] = np.zeros(navailable, dtype='i8')
    potential['TARGETID'] = np.zeros(navailable, dtype='i8')
    offset = 0
    # Sorted by location, then by target, matching the real survey's available-targets table.
    for location in sorted(available):
        tids = sorted(available[location])
        potential['LOCATION'][offset:offset + len(tids)] = location
        potential['FIBER'][offset:offset + len(tids)] = fiber_of_location[location]
        potential['TARGETID'][offset:offset + len(tids)] = tids
        offset += len(tids)

    # astropy's join, not tables.join_left: it returns the rows sorted by target, with the
    # locations of one target in the order of an unstable sort, and every potential assignment
    # file written so far holds that order. The catalogs built from them depend on it, through
    # the row order their random draws follow.
    potential = join(potential, Table(target_table), keys=['TARGETID'], join_type='left')
    if collisions:
        collided = assignment.check_avail_collisions(tileid)
        # (location, target) pairs; reshaped, as a tile can have none (a sparse catalog)
        keys = np.array(list(collided.keys()), dtype='i8').reshape(-1, 2).transpose()
        locids = keys[1] * 10000 + keys[0]
        potential['COLLISION'] = np.isin(potential['TARGETID'] * 10000 + potential['LOCATION'], locids)
    potential['TILEID'] = tileid
    return potential


#: HDF5 group of the potential assignment files (the FITS ones name their table the same).
POTA_GROUP = 'LSS'
#: Compression of the HDF5 potential assignment files (hdf5plugin.Blosc arguments; None, none): blosc zstd level 1 with byte shuffle,
#: as the clustering catalogs, 5 times smaller.
POTA_COMPRESSION = dict(cname='zstd', clevel=1, shuffle=1)
#: The target columns the catalogs need on every potential assignment (mockfactory.desi.lsscat): the targeting bits that select a
#: tracer, and the priorities the assignment table also carries (combine_data would otherwise take the winning target's). Every other
#: target column is joined from the target catalog once there is one row per target (make_full_data).
LSSCAT_COLUMNS = ('BGS_TARGET', 'DESI_TARGET', 'PRIORITY', 'SUBPRIORITY')


class PotentialWriter(object):
    """
    Write potential assignments one tile after the other, as :func:`compute_potential_assignments` computes them.

    To HDF5 (a .h5 or .hdf5 file): one compressed (:data:`POTA_COMPRESSION`), resizable dataset per column in group
    :data:`POTA_GROUP`, the column order in its attribute 'columns', so that a reader takes a few columns without the others
    (:func:`read_potential_assignments`). Else to a FITS table, extension :data:`POTA_GROUP`.

    Parameters
    ----------
    fn : str, Path
        The file to write; its suffix sets the format.
    """
    def __init__(self, fn):
        """Open ``fn`` for writing, HDF5 or FITS after its suffix."""
        self.hdf5, self.size = Path(fn).suffix in ('.h5', '.hdf5'), None
        if self.hdf5:
            import h5py
            self.file = h5py.File(str(fn), 'w')
            self.group = self.file.create_group(POTA_GROUP)
        else:
            import fitsio
            self.file = fitsio.FITS(str(fn), 'rw', clobber=True)

    def append(self, array):
        """
        Append ``array``, the potential assignments of one tile (a structured array, the same columns every call).

        Parameters
        ----------
        array : array
            Potential assignments.
        """
        array = np.asarray(array)
        if not self.hdf5:
            if self.size is None: self.file.write(array, extname=POTA_GROUP)
            else: self.file[-1].append(array)
        else:
            if self.size is None:
                import hdf5plugin
                self.group.attrs['columns'] = list(array.dtype.names)  # the column order, which HDF5 does not keep
                options = {} if POTA_COMPRESSION is None else dict(hdf5plugin.Blosc(**POTA_COMPRESSION))
                for name in array.dtype.names:
                    shape = array[name].shape[1:]
                    self.group.create_dataset(name, shape=(0,) + shape, maxshape=(None,) + shape, dtype=array[name].dtype.newbyteorder('='),
                                              chunks=(1 << 20,) + shape, **options)
            for name in array.dtype.names:
                dataset = self.group[name]
                dataset.resize((self.size or 0) + len(array), axis=0)
                dataset[self.size or 0:] = array[name]
        self.size = (self.size or 0) + len(array)

    def close(self):
        """Close the file."""
        self.file.close()


def read_potential_assignments(fn, columns=None, rows=None):
    """
    Read potential assignments, as :func:`compute_potential_assignments` writes them (HDF5 or FITS).

    From HDF5, each column is read whole and cut in memory, which is contiguous, unlike a FITS row read.

    Parameters
    ----------
    fn : str, Path
        Potential assignment file.
    columns : list, default=None
        Columns to read, in the file's order whatever the order given; those the file lacks are left out. ``None``: all.
    rows : array, default=None
        Indices of the rows to read. ``None``: all.

    Returns
    -------
    potential : array
        Structured array.
    """
    import fitsio
    if Path(fn).suffix not in ('.h5', '.hdf5'):
        names = fitsio.FITS(str(fn))[1].get_colnames()
        return fitsio.read(str(fn), columns=[name for name in names if columns is None or name in columns], rows=rows)
    import h5py
    import hdf5plugin  # noqa: F401  blosc
    with h5py.File(str(fn), 'r') as file:
        group = file[POTA_GROUP]
        names = [name.decode() if isinstance(name, bytes) else str(name) for name in group.attrs['columns']] if 'columns' in group.attrs else sorted(group)
        names = [name for name in names if columns is None or name in columns]
        toret = np.empty(group[names[0]].shape[0] if rows is None else len(rows), dtype=[(name, group[name].dtype) for name in names])
        for name in names:
            toret[name] = group[name][...] if rows is None else group[name][...][rows]
    return toret


def compute_potential_assignments(targets_fn, output_fn, tiles_fn, program='DARK', numproc=1,
                                  collisions=True, output_dir=None, tile_temp_dir=None,
                                  fiberassign_dir=None, columns=None, fba_use_fabs=None):
    """
    Compute the potential assignments of a whole survey, and write them to ``output_fn``.

    Parameters
    ----------
    targets_fn : str
        Path of the mock target catalog.

    output_fn : str
        Path of the potential assignment file to write.

    tiles_fn : str
        Path of the tile file of the release being reproduced, e.g. ``tiles-DARK.fits``.

    program : str, default='DARK'
        Program, 'DARK' or 'BRIGHT'.

    numproc : int, default=1
        Number of processes to run tiles with.

    collisions : bool, default=True
        Whether to flag target-fiber pairs reachable only through a collision.

    output_dir : str, default=None
        Directory for the per-tile target files. Defaults to next to ``output_fn``.

    tile_temp_dir : str, default=None
        Directory for the single-tile footprint files. Defaults to ``output_dir``.

    fiberassign_dir : str, default=None
        Directory of the real fiberassign files.

    columns : list, default=None
        The target columns carried into every potential assignment (TARGETID always). ``None``: for an HDF5 ``output_fn``, those the
        catalogs read on every row (:data:`LSSCAT_COLUMNS`; 65 bytes a row instead of 163 for a dark mock), the others joined from
        the target catalog once there is a row per target; for a FITS one, all of them.

    fba_use_fabs : int, default=None
        fiberassign's ``FIBERASSIGN_USE_FABS`` (:func:`compute_potential_assignments_one_tile`); ``None``: from each tile's run date.
        1 reproduces the potential assignments of the official DR2 AbacusHF_DR2v2 mocks (LSS getpotaDA2_mock.py, run with it
        unset), whose randoms (LSS getpotaDA2_ran.py, 2024) used 0.

    Returns
    -------
    output_fn : Path
        Path of the file that was written.
    """
    import fitsio
    from astropy.table import Table

    output_fn = Path(output_fn)
    if output_dir is None: output_dir = output_fn.parent / 'tartiles'
    if tile_temp_dir is None: tile_temp_dir = output_dir

    targets = read_targets(targets_fn)
    if columns is None and output_fn.suffix in ('.h5', '.hdf5'): columns = list(LSSCAT_COLUMNS)
    columns = list(targets.colnames) if columns is None else ['TARGETID'] + [name for name in columns if name != 'TARGETID']
    # The per-tile selection bisects on declination, so the catalog has to be sorted by it.
    if not np.all(targets['DEC'][:-1] <= targets['DEC'][1:]):
        logger.info('Sorting {:d} targets by declination.'.format(len(targets)))
        targets = targets[np.argsort(targets['DEC'])]

    tiles = Table.read(tiles_fn)
    logger.info('Computing potential assignments for {:d} {} tiles.'.format(len(tiles), program))

    headers = _read_headers([int(tileid) for tileid in tiles['TILEID']], fiberassign_dir=fiberassign_dir,
                            numproc=numproc)
    hardware_cache = _HardwareCache()
    # Loading the hardware is not thread safe and the run dates repeat, so warm the cache first.
    for rundate in sorted({header['RUNDATE'] for header in headers}):
        hardware_cache.get(rundate)
    logger.info('Loaded {:d} distinct focal plane state(s).'.format(len(hardware_cache.ranges)))

    utils.mkdir(output_fn.parent)
    tmp_fn = output_fn.parent / (output_fn.name + '.tmp' + output_fn.suffix)
    writer = PotentialWriter(tmp_fn)
    ntotal = ncollision = 0

    start = time.time()
    tree = build_target_tree(targets)
    logger.info('Built a tree over {:d} targets in {:.0f} s.'.format(len(targets), time.time() - start))
    _context.update(targets=targets, columns=columns, hardware_cache=hardware_cache,
                    tile_temp_dir=tile_temp_dir, collisions=collisions, tree=tree, fba_use_fabs=fba_use_fabs)

    # The tiles are independent, and the focal plane cache is warmed above so every worker
    # inherits it rather than loading the hardware itself, which is not thread safe. The
    # results are consumed in tile order, so the output is the same as a serial loop would
    # give; ProcessPoolExecutor rather than a pool, because a pool quietly replaces a worker
    # the kernel kills and then waits forever for the result it was carrying.
    work = list(zip(tiles, headers))
    if numproc > 1:
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(max_workers=numproc)
        results = pool.map(_one_tile, work, chunksize=8)
    else:
        pool, results = None, map(_one_tile, work)

    for itile, potential in enumerate(results):
        ntotal += potential.size
        if collisions: ncollision += int(potential['COLLISION'].sum())
        writer.append(potential)
        if (itile + 1) % 200 == 0:
            logger.info('Processed {:d}/{:d} tiles.'.format(itile + 1, len(tiles)))
    writer.close()
    os.rename(tmp_fn, output_fn)
    if pool is not None: pool.shutdown()
    logger.info('Wrote {:d} potential assignments ({:d} collisions) to {}.'.format(
        ntotal, ncollision, output_fn))
    return output_fn


def _read_header(tileid_and_dir):
    """Read the header keywords of the real fiberassign file of one tile the potential assignments need (RUNDATE...)."""
    import fitsio
    tileid, fiberassign_dir = tileid_and_dir
    header = fitsio.read_header(utils.get_fiberassign_fn(tileid, fiberassign_dir=fiberassign_dir))
    return {name: header[name] for name in ['RUNDATE', 'MTLTIME', 'FA_RUN', 'FA_HA', 'FIELDROT']}


def _read_headers(tileids, fiberassign_dir=None, numproc=1):
    """Read :func:`_read_header` for each of ``tileids``, ``numproc`` files at a time."""
    args = [(tileid, fiberassign_dir) for tileid in tileids]
    if numproc > 1:
        from multiprocessing import Pool
        with Pool(processes=numproc) as pool:
            return pool.map(_read_header, args)
    return [_read_header(arg) for arg in args]

"""
The alternative MTL loop.

Actions are carried out in the order the real survey did them. An ``fa`` action assigns a tile
against the ledgers as they stand, and records which alternative target landed on each fiber.
The ``update`` action that follows takes the real redshifts of that tile, relabels them with
the alternative target that shares their fiber, and folds them into the alternative ledgers:
the alternative survey then carries on from a state that differs from the real one only
through which target won each fiber.

Realizations are independent, so they are spread over the ranks of an MPI communicator.
"""

import os
from pathlib import Path
import time
import logging

import numpy as np

from . import utils
from ...utils import fork_map
from .assignment import do_fiber_assignment, AssignmentStore
from .reprocess import reprocess_state
from .ledger import get_ledger_dir
from .tiletracker import SUPPORTED_ACTIONTYPES, get_actions, mark_actions_done, read_tile_tracker


logger = logging.getLogger('altmtl.loop')


def _to_big_endian(table):
    """
    Return ``table`` with every field big-endian.

    The ledger update compares against the on-disk data model, which is big-endian as fits
    files are, while a table just read through astropy may not be.
    """
    from astropy.table import Table

    array = table.as_array()
    for name in array.dtype.names:
        byteorder = array.dtype[name].byteorder
        if byteorder == '<' or (byteorder == '=' and np.little_endian):
            return Table(array.byteswap().view(array.dtype.newbyteorder('>')))
    return table.copy()


def read_zfix(zfix):
    """
    Read the redshifts that replace the real ones for some targets, as ``(targetid, z)``.

    ``zfix`` is a text file with two columns, TARGETID and redshift, the format of the
    ``qsos/qso<i>.txt`` files of the DR2 mocks; or the pair already read, which is returned as is.
    Targets are sorted by TARGETID, so :func:`fix_redshifts` can look them up by binary search.

    Parameters
    ----------
    zfix : str, tuple, None
        Path of the text file, or the ``(targetid, z)`` pair already read, or ``None``.

    Returns
    -------
    zfix : tuple, None
        ``(targetid, z)``, sorted by target identifier (int64 and float arrays); ``None`` if ``zfix`` is ``None``.
    """
    if zfix is None or isinstance(zfix, tuple):
        return zfix
    # Read as floats, then cast, as LSS does: TARGETIDs of mock targets are far below 2**53.
    targetid, z = np.loadtxt(zfix, unpack=True)
    targetid = targetid.astype('i8')
    order = np.argsort(targetid)
    return targetid[order], z[order]


def fix_redshifts(zcat, zfix):
    """
    Give the targets of ``zfix`` their own redshift, in place, rather than the real one.

    An alternative observation reuses the redshift of the real target on the same fiber, so a
    mock quasar would otherwise have the number of observations of whatever the survey saw
    there. The DR2 mocks replace it with the mock quasar's own redshift, which is what decides
    whether it is followed up as a high redshift quasar, and zero ``Z_QN``, as LSS
    `update_alt_ledger` does with ``zfix``. Only updates are fixed, not reprocessing, also as
    LSS does.

    Parameters
    ----------
    zcat : astropy.table.Table
        Redshift catalog, with ``TARGETID`` and ``Z`` (and optionally ``Z_QN``) columns, target identifiers
        already relabelled to this realization; modified in place.

    zfix : tuple, None
        ``(targetid, z)`` sorted by target identifier, as :func:`read_zfix` returns it; ``None`` changes nothing.

    Returns
    -------
    zcat : astropy.table.Table
        The same catalog, the ``zfix`` targets given their own ``Z`` and a zero ``Z_QN``.
    """
    if zfix is None:
        return zcat
    targetid, z = zfix
    tid = np.asarray(zcat['TARGETID'])
    index = np.clip(np.searchsorted(targetid, tid), 0, targetid.size - 1)
    mask = targetid[index] == tid
    zcat['Z'][mask] = z[index[mask]].astype(zcat['Z'].dtype)
    if 'Z_QN' in zcat.colnames:
        zcat['Z_QN'][mask] = 0.
    return zcat


def update_ledgers(altmtl_dir, action, fiber_map, survey='main', obscon='dark', zcat_dir=None,
                   numobs_from_ledger=True, state=None, zfix=None):
    """
    Carry out one ``update`` action: fold the real observations of a tile into the ledgers.

    Parameters
    ----------
    altmtl_dir : str
        Directory of the realization.

    action : astropy.table.Row
        Action to carry out, giving the tile and its archive date.

    fiber_map : FiberMap
        Correspondence between the real and the alternative assignment of this tile.

    survey : str, default='main'
        Survey to replay.

    obscon : str, default='dark'
        Observing conditions.

    zcat_dir : str, default=None
        Directory holding the real redshift catalogs. Defaults to the daily reduction.

    numobs_from_ledger : bool, default=True
        Whether to take the number of observations so far from the ledger rather than from the
        redshift catalog.

    state : LedgerState, default=None
        State to fold the observations into, instead of the healpix ledgers.

    zfix : str, tuple, default=None
        Redshifts replacing the real ones for some targets, see :func:`read_zfix`.

    Returns
    -------
    nz : int
        Number of redshifts folded in; with ``state``, the number of targets whose state changed,
        as :meth:`~mockfactory.desi.altmtl.state.LedgerState.update` returns it.
    """
    from astropy.table import Table
    from desitarget.mtl import make_zcat, update_ledger

    if zcat_dir is None: zcat_dir = utils.ZCAT_DIR

    zcat = _to_big_endian(Table(make_zcat(zcat_dir, [action], obscon.upper(), survey)))
    # The real observation of a fiber becomes an observation of whichever target the
    # alternative assignment put on that same fiber.
    alt_zcat = zcat.copy()
    alt_zcat['TARGETID'] = fiber_map.real_to_alt(zcat['TARGETID'])
    fix_redshifts(alt_zcat, read_zfix(zfix))

    if state is not None:
        return state.update(alt_zcat, obscon=obscon, numobs_from_ledger=numobs_from_ledger)
    from .compat import supported
    update_ledger(get_ledger_dir(altmtl_dir, survey=survey, obscon=obscon), alt_zcat,
                  obscon=obscon.upper(), numobs_from_ledger=numobs_from_ledger,
                  **supported(update_ledger, tabform='ascii.ecsv'))
    return len(alt_zcat)


def reprocess_ledgers(altmtl_dir, action, fiber_map, survey='main', obscon='dark', zcat_dir=None,
                      state=None, scratch_dir=None, via_ledgers=False):
    """
    Carry out one ``reproc`` action: refold a tile the spectroscopic pipeline reprocessed.

    A tile whose reduction changed cannot simply be folded in again: every observation of the
    targets it holds has to be replayed from their unobserved state, in tile order, because a
    changed redshift can alter how many observations a target went on to request. That replay
    is :func:`desitarget.mtl.reprocess_ledger`, the same code the real survey runs; only the
    redshift catalog handed to it is relabelled through ``fiber_map``.

    Parameters
    ----------
    altmtl_dir : str
        Directory of the realization.

    action : astropy.table.Row
        Action to carry out.

    fiber_map : FiberMap
        Correspondence between the real and the alternative assignment of this tile.

    survey : str, default='main'
        Survey to replay.

    obscon : str, default='dark'
        Observing conditions.

    zcat_dir : str, default=None
        Directory holding the real redshift catalogs.

    state : LedgerState, default=None
        State to reprocess within, instead of the healpix ledgers.

    scratch_dir : str, default=None
        Where to put the ledgers handed to desitarget when ``via_ledgers`` is set. Defaults to
        the system temporary directory, which on a compute node is local and therefore fast.

    via_ledgers : bool, default=False
        Whether to replay by handing healpix ledgers to desitarget rather than against the
        state directly. Slower by more than an order of magnitude, and kept because it is what
        the in-memory replay was checked against.

    Returns
    -------
    timestamps : dict
        Timestamp at which each reprocessed tile was refolded.
    """
    import tempfile
    import shutil
    from astropy.table import Table
    from desitarget.mtl import make_zcat, reprocess_ledger

    if zcat_dir is None: zcat_dir = utils.ZCAT_DIR

    # Reprocessing revisits tiles that overlap the one being reprocessed, so a target may
    # legitimately appear more than once here.
    zcat = _to_big_endian(Table(make_zcat(zcat_dir, [action], obscon.upper(), survey, allow_overlaps=True)))
    alt_zcat = zcat.copy()
    alt_zcat['TARGETID'] = fiber_map.real_to_alt(zcat['TARGETID'])

    # Relabelling a redshift catalog rewrites which target an observation belongs to, but the
    # positions in it are still the real survey's. An update never writes them, so it does not
    # matter there; reprocessing does write them, and a mock target would end up sitting where
    # the real target it replaced sat, up to a fiber patrol radius away. So the positions are
    # substituted too.
    if state is not None:
        index = state._index_of(alt_zcat['TARGETID'])
        found = index >= 0
        for name in ['RA', 'DEC']:
            if name in alt_zcat.colnames:
                values = np.asarray(alt_zcat[name]).copy()
                values[found] = state.current[name][index[found]]
                alt_zcat[name] = values
        nmoved = int((np.asarray(zcat['RA'])[found] != np.asarray(alt_zcat['RA'])[found]).sum())
        if nmoved:
            logger.debug('Tile {}: restored the mock positions of {:d} reprocessed '
                         'target(s).'.format(action['TILEID'], nmoved))
    else:
        logger.warning('Reprocessing against ledgers writes the real survey positions onto the '
                       'reprocessed mock targets; pass a state to avoid it.')

    if state is None:
        return reprocess_ledger(get_ledger_dir(altmtl_dir, survey=survey, obscon=obscon), alt_zcat,
                                obscon=obscon.upper())

    # The replay happens against the state itself. Handing the healpixels to desitarget on
    # disk instead works too and is what validated this, but the round trip through ecsv and
    # its per-row Python loops cost around 25 s a tile, against 268 of them for DA2.
    if via_ledgers:
        healpixels = state.healpixels_of(alt_zcat['RA'], alt_zcat['DEC'])
        tmpdir = tempfile.mkdtemp(prefix='altmtl-reproc-', dir=scratch_dir)
        try:
            state.write_ledgers(tmpdir, survey=survey, obscon=obscon, healpixels=healpixels)
            timestamps = reprocess_ledger(get_ledger_dir(tmpdir, survey=survey, obscon=obscon),
                                          alt_zcat, obscon=obscon.upper())
            state.absorb_ledgers(get_ledger_dir(tmpdir, survey=survey, obscon=obscon),
                                 healpixels, survey=survey, obscon=obscon)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        return timestamps
    return reprocess_state(state, alt_zcat, obscon=obscon, survey=survey)


def update_batch(altmtl_dir, actions, fiber_maps, state, survey='main', obscon='dark',
                 zcat_dir=None, numobs_from_ledger=True, numproc=1, zfix=None):
    """
    Fold a whole batch of observed tiles into the state at once.

    The real survey updated its ledgers for a pass of tiles in one go, and the work divides the
    same way here: the redshift catalogs are read in parallel, relabelled through each tile's
    fiber map, and then handed to :func:`desitarget.mtl.make_mtl` as a single catalog. One call
    over a batch costs a fraction of one call per tile.

    That merge is only sound while no target was observed on two tiles of the batch, since the
    number of observations of such a target would be raised once instead of twice. It is
    checked rather than assumed, and the batch falls back to one update per tile when it fails.

    Parameters
    ----------
    altmtl_dir : str
        Directory of the realization.

    actions : list
        Update actions sharing a timestamp.

    fiber_maps : dict
        Fiber map of each tile of the batch.

    state : LedgerState
        State to fold the observations into.

    survey : str, default='main'
        Survey to replay.

    obscon : str, default='dark'
        Observing conditions.

    zcat_dir : str, default=None
        Directory holding the real redshift catalogs.

    numobs_from_ledger : bool, default=True
        Whether to take the number of observations so far from the state.

    numproc : int, default=1
        Number of processes to read the redshift catalogs with.

    zfix : str, tuple, default=None
        Redshifts replacing the real ones for some targets, see :func:`read_zfix`.

    Returns
    -------
    nupdated : int
        Number of targets whose state changed.
    """
    from astropy.table import vstack

    zcats = read_zcats(actions, survey=survey, obscon=obscon, zcat_dir=zcat_dir, numproc=numproc)
    zfix = read_zfix(zfix)
    relabelled = []
    for action in actions:
        tileid = int(action['TILEID'])
        zcat = zcats[tileid].copy()
        zcat['TARGETID'] = fiber_maps[tileid].real_to_alt(zcats[tileid]['TARGETID'])
        relabelled.append(fix_redshifts(zcat, zfix))

    merged = vstack(relabelled)
    targetid = np.asarray(merged['TARGETID'])
    # Only targets this realization holds can collide; the others go to sky and are dropped.
    held = targetid[state._index_of(targetid) >= 0]
    if np.unique(held).size != held.size:
        logger.info('{:d} target(s) were observed on more than one tile of this batch; folding '
                    'the tiles in one at a time.'.format(held.size - np.unique(held).size))
        return sum(state.update(zcat, obscon=obscon, numobs_from_ledger=numobs_from_ledger)
                   for zcat in relabelled)
    return state.update(merged, obscon=obscon, numobs_from_ledger=numobs_from_ledger)


#: Set in the parent before forking, so that the workers of a fiber assignment batch inherit
#: it rather than being handed it through a pickle: a loaded focal plane does not pickle.
_batch_options = {}


def _assign_one(tileid):
    """Carry out the fiber assignment of one tile, in a worker of a batch: the tile, and its assignment if kept in memory."""
    kwargs = _batch_options['kwargs']
    result = do_fiber_assignment(_batch_options['altmtl_dir'], tileid, **kwargs)
    return tileid, (result[1] if kwargs.get('return_assignment', False) else None)


#: Directory where the real redshift catalog of each tile is kept once read (make_zcat: ten petal files, half the cost of an update, the
#: same for every mock), keyed by the tile, its action and the reading options: None, read every time (run_mocks zcat_cache_dir).
ZCAT_CACHE_DIR = None


def _read_zcat(action):
    """Read the real redshift catalog of one tile (from ZCAT_CACHE_DIR if there). Read-only, so it parallelises freely."""
    import hashlib
    import h5py
    from astropy.table import Table
    from desitarget.mtl import make_zcat
    from ..tables import write_h5_table, read_h5_table

    options = _batch_options
    fn = None
    if ZCAT_CACHE_DIR is not None:
        names = getattr(action, 'colnames', None) or action.dtype.names
        key = repr((str(options['zcat_dir']), options['obscon'].upper(), options['survey'], [(name, str(action[name])) for name in names]))
        fn = Path(ZCAT_CACHE_DIR) / '{:06d}-{}.h5'.format(int(action['TILEID']), hashlib.md5(key.encode()).hexdigest()[:16])
        if fn.exists():
            with h5py.File(fn, 'r') as file:
                return int(action['TILEID']), read_h5_table(file)
    zcat = _to_big_endian(Table(make_zcat(options['zcat_dir'], [action], options['obscon'].upper(),
                                          options['survey'])))
    if fn is not None:
        fn.parent.mkdir(parents=True, exist_ok=True)
        tmp_fn = '{}.{:d}.tmp'.format(fn, os.getpid())
        with h5py.File(tmp_fn, 'w') as file:
            write_h5_table(file, zcat)
        os.replace(tmp_fn, fn)
    return int(action['TILEID']), zcat


def read_zcats(actions, survey='main', obscon='dark', zcat_dir=None, numproc=1):
    """
    Read the redshift catalogs of ``actions``, in parallel.

    Each one reads the ten petal files of a tile, which is half the cost of an update and is
    pure input, so it is worth doing for the whole batch at once. The reading options are set in
    the module's ``_batch_options`` for the forked workers, and catalogs are cached in
    :data:`ZCAT_CACHE_DIR` if it is set.

    Parameters
    ----------
    actions : list
        Update actions, one per tile.

    survey : str, default='main'
        Survey to replay.

    obscon : str, default='dark'
        Observing conditions.

    zcat_dir : str, default=None
        Directory holding the real redshift catalogs. Defaults to the daily reduction.

    numproc : int, default=1
        Number of processes to read the catalogs with.

    Returns
    -------
    zcats : dict
        Redshift catalog of each tile, keyed by tile identifier.
    """
    if zcat_dir is None: zcat_dir = utils.ZCAT_DIR
    _batch_options.update(zcat_dir=zcat_dir, survey=survey, obscon=obscon)
    return dict(fork_map(_read_zcat, actions, numproc=numproc))


def group_actions(actions):
    """
    Split ``actions`` into the runs that can be carried out together.

    An assignment reads the ledgers and does not write them, so any run of consecutive
    assignments is independent whatever their timestamps, and they are grouped on that alone.
    The real survey assigned tiles in passes, but it also assigned them one at a time, and
    requiring a shared timestamp leaves those singletons taking a whole round each: over DA2
    it is the difference between 304 groups with 97 singletons and 148 groups with 4.

    Updates do write, so they are grouped only when they share a timestamp, which is what the
    real survey did in one pass, and they are independent of each other only while no target
    was observed on two of their tiles, which the caller checks.

    Anything else is its own run, because an update changes what the next assignment reads.

    Parameters
    ----------
    actions : astropy.table.Table
        Actions, in the order they must be carried out.

    Yields
    ------
    run : list
        Actions that may be carried out together.
    """
    run = []
    for action in actions:
        if run and action['ACTIONTYPE'] == run[0]['ACTIONTYPE'] \
                and (run[0]['ACTIONTYPE'] == 'fa'
                     or (run[0]['ACTIONTYPE'] == 'update'
                         and action['ACTIONTIME'] == run[0]['ACTIONTIME'])):
            run.append(action)
            continue
        if run: yield run
        run = [action]
    if run: yield run


def warm_hardware(tileids, fiberassign_dir=None):
    """
    Load the focal plane state of every distinct run date among ``tileids``.

    Loading one costs seconds, and fiberassign reloads it per tile from a cache held inside
    desimodel. Warming that cache in the parent before forking means a batch pays once per run
    date rather than once per tile per worker. The states go to
    :func:`mockfactory.desi.altmtl.assignment.cached_load_hardware`, with fiberassign's default exclusion
    margins; only the last :data:`~mockfactory.desi.altmtl.assignment.HARDWARE_CACHE_SIZE` run dates are loaded.

    Parameters
    ----------
    tileids : list
        Tiles of the batch.

    fiberassign_dir : str, default=None
        Directory of the real fiberassign files, whose headers give the run dates.

    Returns
    -------
    rundates : list
        The distinct run dates that were loaded.
    """
    import fitsio
    from fiberassign.hardware import get_default_exclusion_margins
    from .assignment import cached_load_hardware, HARDWARE_CACHE_SIZE

    rundates = []
    for tileid in tileids:
        header = fitsio.read_header(utils.get_fiberassign_fn(tileid, fiberassign_dir=fiberassign_dir))
        rundate = str(header['RUNDATE'])
        if rundate not in rundates: rundates.append(rundate)
    margins = get_default_exclusion_margins()
    # into the cache fiberassign takes its focal plane from (cached_load_hardware), which the workers inherit at fork: the batch
    # then builds each run date once, not once per tile per worker
    for rundate in rundates[-HARDWARE_CACHE_SIZE:]:
        cached_load_hardware(rundate=rundate, add_margins=margins)
    return rundates


def run_realization(altmtl_dir, survey='main', obscon='dark', zcat_dir=None, numobs_from_ledger=True,
                    overwrite=False, fiberassign_dir=None, fiberassign_input_dir=None, nactions=None,
                    numproc=1, state=None, scratch_dir=None, tmp_dir=None, load_targets='file',
                    zfix=None, tile_subpriority=None, assignments='file'):
    """
    Replay the survey for one realization, carrying out every action not yet done.

    Parameters
    ----------
    altmtl_dir : str
        Directory of the realization, e.g. ``.../altmtl0/Univ000``.

    survey : str, default='main'
        Survey to replay.

    obscon : str, default='dark'
        Observing conditions.

    zcat_dir : str, default=None
        Directory holding the real redshift catalogs.

    numobs_from_ledger : bool, default=True
        Whether to take the number of observations so far from the ledger.

    overwrite : bool, default=False
        Whether to redo assignments that already exist.

    fiberassign_dir : str, default=None
        Directory of the real fiberassign files.

    fiberassign_input_dir : str, default=None
        Directory of the real per-tile assignment inputs.

    nactions : int, default=None
        Stop after this many actions. Useful to try the loop out on a few tiles.

    numproc : int, default=1
        Number of processes to assign a batch of tiles with. Assignments sharing a timestamp
        are independent, so they run together; updates stay sequential, as each rewrites the
        ledgers the next assignment reads.

    state : LedgerState, default=None
        Merged target list to replay against, held in memory. The healpix ledgers are then
        never read or written, which is most of the cost of a replay. A batch of assignments
        inherits it by fork, and the updates that follow change it in the parent.

    scratch_dir : str, default=None
        Where to put the ledgers handed to desitarget when reprocessing against a state.

    tmp_dir : str, default=None
        Where to put the per-tile target files, which are read once and thrown away. Defaults
        to memory.

    load_targets : str, default='file'
        How the science targets reach fiberassign, ``'file'`` or ``'memory'``; see
        :func:`mockfactory.desi.altmtl.assignment.do_fiber_assignment`.

    zfix : str, tuple, default=None
        Redshifts replacing the real ones for some targets on every update, see
        :func:`read_zfix`. The DR2 mocks give their quasars their own redshift this way.

    tile_subpriority : int, str, default=None
        Subpriorities each tile breaks its ties with, drawn afresh per tile as SV3 did; see
        :func:`mockfactory.desi.altmtl.assignment.set_tile_subpriority`. ``None`` keeps those
        of the state, as the main survey does.

    assignments : str, default='file'
        Where the alternative assignments go. ``'file'``: fiberassign's ``fba-<tileid>.fits`` per tile, read back for each
        fiber map (and merged afterwards by :func:`mockfactory.desi.altmtl.assignment.merge_alt_assignments`). ``'memory'``:
        nothing per tile, the assignment of each tile kept by an
        :class:`~mockfactory.desi.altmtl.assignment.AssignmentStore` (appended to an in-progress file as the tiles are assigned,
        so that an interrupted replay resumes) and written, once no action is left, as the merged file the per-tile files would
        merge into.

    Returns
    -------
    nactions : int
        Number of actions carried out.

    Raises
    ------
    ValueError
        If ``altmtl_dir`` looks like the real surveyops ledgers ('trunk' or 'ops' in the path).

    NotImplementedError
        If the action list holds an action type the loop cannot carry out.
    """
    # str(), since altmtl_dir may be a Path: this guard must never fail open.
    if 'trunk' in str(altmtl_dir).lower() or 'ops' in str(altmtl_dir).lower():
        raise ValueError('refusing to update ledgers in {}: the path looks like the real '
                         'surveyops ledgers'.format(altmtl_dir))

    actions = get_actions(read_tile_tracker(altmtl_dir, survey=survey, obscon=obscon), done=False)
    if nactions is not None:
        actions = actions[:nactions]
    unsupported = set(np.unique(actions['ACTIONTYPE'])) - set(SUPPORTED_ACTIONTYPES)
    if unsupported:
        raise NotImplementedError(
            'action list holds {} action(s), which the loop cannot carry out; replaying past them '
            'would diverge from the real survey'.format(sorted(unsupported)))

    logger.info('{}: carrying out {:d} action(s) with {:d} process(es).'.format(
        altmtl_dir, len(actions), numproc))
    zfix = read_zfix(zfix)
    if zfix is not None:
        logger.info('Updates take the redshift of {:d} target(s) from zfix.'.format(zfix[0].size))
    if numproc > 1 and os.environ.get('OMP_NUM_THREADS') != '1':
        # fiberassign is threaded, so each worker would otherwise spawn as many threads as the
        # node has cores. Leaving it unset turns an 8x speed-up into a slowdown.
        logger.warning('OMP_NUM_THREADS is {}, not 1; with {:d} processes fiberassign will '
                       'oversubscribe the node and run slower than sequentially.'.format(
                           os.environ.get('OMP_NUM_THREADS', 'unset'), numproc))
    if assignments not in ('file', 'memory'):
        raise ValueError("assignments must be 'file' or 'memory', not {!r}".format(assignments))
    store = AssignmentStore(altmtl_dir, survey=survey, obscon=obscon) if assignments == 'memory' else None
    kwargs = dict(survey=survey, obscon=obscon, overwrite=overwrite, fiberassign_dir=fiberassign_dir,
                  fiberassign_input_dir=fiberassign_input_dir, state=state, tmp_dir=tmp_dir,
                  load_targets=load_targets, tile_subpriority=tile_subpriority, store=store,
                  in_memory=store is not None, return_assignment=store is not None)
    idone = 0
    for run in group_actions(actions):
        if run[0]['ACTIONTYPE'] == 'update' and len(run) > 1 and state is not None:
            # A pass of observed tiles, folded into the state in one go.
            start = time.time()
            fiber_maps = {int(action['TILEID']):
                          do_fiber_assignment(altmtl_dir, int(action['TILEID']),
                                              **dict(kwargs, overwrite=False, return_assignment=False))
                          for action in run}
            nupdated = update_batch(altmtl_dir, run, fiber_maps, state, survey=survey,
                                    obscon=obscon, zcat_dir=zcat_dir,
                                    numobs_from_ledger=numobs_from_ledger, numproc=numproc,
                                    zfix=zfix)
            mark_actions_done(altmtl_dir, run, survey=survey, obscon=obscon)
            idone += len(run)
            logger.info('Actions {:d}/{:d} done: update on {:d} tiles, {:d} targets changed, '
                        'in {:.1f} s.'.format(idone, len(actions), len(run), nupdated,
                                              time.time() - start))
            continue

        if run[0]['ACTIONTYPE'] == 'fa' and len(run) > 1 and numproc > 1:
            # A batch of assignments, all reading the same state of the ledgers.
            tileids = [int(action['TILEID']) for action in run]
            start = time.time()
            # SV tiles are assigned by an older fiberassign in a process of its own, which loads
            # its own focal plane: warming this one would only fail on their run dates.
            rundates = [] if survey.lower() != 'main' else warm_hardware(tileids, fiberassign_dir=fiberassign_dir)
            if state is not None:
                # Built once here rather than once per worker; see LedgerState.build_index.
                state.build_index()
            _batch_options.update(altmtl_dir=altmtl_dir, kwargs=kwargs)
            # Forked workers inherit the focal planes just loaded; spawned ones would not.
            results = fork_map(_assign_one, tileids, numproc=numproc)
            if store is not None:
                store.add([table for _, table in results])
            mark_actions_done(altmtl_dir, run, survey=survey, obscon=obscon)
            idone += len(run)
            logger.info('Actions {:d}/{:d} done: fa on {:d} tiles ({:d} run date(s)) in {:.1f} s.'.format(
                idone, len(actions), len(run), len(rundates), time.time() - start))
            continue

        for action in run:
            tileid = int(action['TILEID'])
            if action['ACTIONTYPE'] == 'fa':
                result = do_fiber_assignment(altmtl_dir, tileid, **kwargs)
                if store is not None:
                    store.add([result[1]])
            else:
                # The map of the assignment the fa action of this tile made (its file, or the store).
                fiber_map = do_fiber_assignment(altmtl_dir, tileid, **dict(kwargs, overwrite=False, return_assignment=False))
                if action['ACTIONTYPE'] == 'update':
                    nz = update_ledgers(altmtl_dir, action, fiber_map, survey=survey, obscon=obscon,
                                        zcat_dir=zcat_dir, numobs_from_ledger=numobs_from_ledger,
                                        state=state, zfix=zfix)
                    logger.debug('Tile {:d}: folded in {:d} redshift(s).'.format(tileid, nz))
                else:
                    timestamps = reprocess_ledgers(altmtl_dir, action, fiber_map, survey=survey,
                                                   obscon=obscon, zcat_dir=zcat_dir, state=state,
                                                   scratch_dir=scratch_dir)
                    logger.debug('Tile {:d}: reprocessed, {:d} tile(s) refolded.'.format(
                        tileid, len(timestamps)))
            mark_actions_done(altmtl_dir, [action], survey=survey, obscon=obscon)
            idone += 1
            logger.info('Action {:d}/{:d} done: {} on tile {:d} at {}.'.format(
                idone, len(actions), action['ACTIONTYPE'], tileid, action['ACTIONTIME']))
    if store is not None and not len(get_actions(read_tile_tracker(altmtl_dir, survey=survey, obscon=obscon), done=False)):
        store.finalize()
    return len(actions)


def run_altmtl(base_dir, realizations=1, survey='main', obscon='dark', mpicomm=None, **kwargs):
    """
    Replay the survey for several realizations, one rank per realization.

    Parameters
    ----------
    base_dir : str
        Directory holding the realizations, as ``Univ000``, ``Univ001``, and so on. It may hold
        a ``{:d}``-style field, in which case it is formatted with the realization index: that
        is how a set of mocks, each with its own single realization, is laid out.

    realizations : int, list, default=1
        Number of realizations, or the list of realization indices to run.

    survey : str, default='main'
        Survey to replay.

    obscon : str, default='dark'
        Observing conditions.

    mpicomm : MPI communicator, default=None
        Communicator to spread realizations over. Defaults to ``COMM_WORLD``.

    kwargs : dict
        Other arguments for :func:`run_realization`.

    Returns
    -------
    nactions : int
        Total number of actions carried out, over all realizations.
    """
    from mpi4py import MPI

    if mpicomm is None: mpicomm = MPI.COMM_WORLD
    if np.ndim(realizations) == 0: realizations = list(range(realizations))

    nactions = 0
    for realization in realizations[mpicomm.rank::mpicomm.size]:
        if '{' in base_dir:
            altmtl_dir = base_dir.format(realization)
        else:
            altmtl_dir = utils.get_universe_dir(base_dir, realization=realization)
        start = MPI.Wtime()
        nactions += run_realization(altmtl_dir, survey=survey, obscon=obscon, **kwargs)
        logger.info('Realization {:d} replayed in elapsed time {:.2f} s.'.format(
            realization, MPI.Wtime() - start))

    return mpicomm.allreduce(nactions)
